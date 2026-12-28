"""Dense verifier ownership, global IDs and TP agreement for the Ergo draft walk."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.model_executor.runner_utils.capture_mode import model_capture_mode
from sglang.srt.models.dspark import DSparkDraftMixin, VanillaMarkov
from sglang.srt.runtime_context import get_exec, get_parallel, get_spec, reset_context
from sglang.srt.speculative.dspark_components import dspark_ergo_proposal as proposal
from sglang.srt.speculative.dspark_components.dspark_draft import (
    DraftNoise,
    draft_noise_key,
)
from sglang.srt.speculative.dspark_components.dspark_draft_sampler import (
    DsparkDraftSampler,
)
from sglang.srt.speculative.spec_tp_sync import SpecTpSync
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, publish_build_topology

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class _Model(SimpleNamespace):
    compute_base_logits = DSparkDraftMixin.compute_base_logits
    sample_from_anchor = True
    confidence_head = logits_mup_width_multiplier = _base_logits_gatherer = None


class TestErgoShardedProposal(CustomTestCase):
    def setUp(self):
        publish_build_topology(tp_size=8, ep_size=8, shared_experts_tp_size=8)
        self.addCleanup(reset_context)
        self.enterContext(envs.SGLANG_SPEC_TP_SYNC.override("init"))
        self.enterContext(envs.SGLANG_OPT_ERGO_SHARDED_PROPOSAL.override(False))
        self.enterContext(
            get_spec().override(
                speculative_use_block_verification=True,
                speculative_dspark_lm_head_dtype=None,
            )
        )
        self.group = SimpleNamespace(world_size=8, rank_in_group=7, cpu_group=object())
        self.enterContext(get_parallel().override(tp_group=self.group))

    def test_partial_winners_keep_global_order_and_bits(self):
        for bs in proposal._BUCKETS:
            partials = torch.arange(8 * bs * 64, dtype=torch.int32).view(8, bs, 64)
            partials[:, :, 0] = -2147483648  # negative zero
            partials[:, :, 2] = 0x7FC00123  # NaN payload

            def gather(words):
                self.assertEqual(words.shape, (1, bs * 128))
                self.assertTrue(
                    torch.equal(words.view(torch.int32).view(bs, 64), partials[7])
                )
                return partials.view(torch.bfloat16).reshape(1, -1)

            exchange = proposal._ProposalGather(None, gather)
            result = exchange.gather_stacked(partials[7].view(torch.float32))
            self.assertTrue(
                torch.equal(result.view(torch.int32), partials.view(8 * bs, 64))
            )

    @torch.no_grad()
    def test_folded_walk_matches_dense_and_preserves_verifier_storage(self):
        # Give rank seven all probability mass. The CPU reference sampler
        # needs only that rank's winners, but still uses global Philox offsets.
        class Gather:
            def __call__(self, local):
                self.borrowed = torch.nn.functional.pad(
                    local, (112, 0), value=-torch.inf
                )
                return self.borrowed

            def gather_stacked(self, x):
                return x

        gather = Gather()
        head = VanillaMarkov(vocab_size=128, markov_rank=4).bfloat16()
        model = _Model(
            markov_head=head,
            lm_head=SimpleNamespace(
                org_vocab_size=128,
                quant_method=None,
                weight=torch.randn(16, 4, dtype=torch.bfloat16),
            ),
            _ergo_draft_gather=SimpleNamespace(try_gather=gather),
        )
        sampler = DsparkDraftSampler(
            model=model,
            gamma=8,
            max_bs=4,
            device="cpu",
            sampling_params_table=None,
            tp_sync=SpecTpSync(self.group),
            greedy_draft=False,
            noise=DraftNoise(
                key=draft_noise_key(42), offset=torch.zeros(1, dtype=torch.int64)
            ),
        )
        self.assertIsNone(sampler._ergo_proposal)
        dense = sampler.step_logits = torch.full((4, 8, 128), -1, dtype=torch.bfloat16)
        sampler.params.step_temperatures.copy_(torch.tensor([0.0, 0.7, 1.1, 1.0]))
        fast = proposal.ErgoShardedProposal(head, self.group, (3,), gather)
        sampler._ergo_proposal = fast
        self.assertFalse(fast.supports(3))
        hidden = torch.randn(24, 4, dtype=torch.bfloat16)
        anchor = torch.tensor([7, 8, 9])
        args = (hidden, hidden.view(3, 8, -1), anchor, 3)
        for offset in (0, 2**32 - 1):
            sampler._noise.offset.fill_(offset)
            control, _ = sampler._markov_block(*args)
            expected = dense.clone()
            dense[:3].zero_()
            sampler._noise.offset.fill_(offset)
            with model_capture_mode():
                self.assertTrue(fast.supports(3))
                self.assertFalse(fast.supports(4))
                ids, features = sampler._markov_block(*args)
            gather.borrowed.zero_()
            fast.scratch.zero_()
            self.assertIs(sampler.step_logits, dense)
            self.assertIs(features, hidden)
            self.assertTrue(torch.equal(ids, control))
            self.assertTrue(torch.equal(sampler.out[:24], control.flatten()))
            self.assertTrue(
                torch.equal(dense.view(torch.int16), expected.view(torch.int16))
            )
            self.assertEqual(sampler._noise.offset.item(), offset + 1)
            self.assertIsNone(head.vocab_shard)
            self.assertIsNone(head._w2_rows)
            self.assertFalse(sampler.sharded_accept)
            hidden.neg_()

    def test_collective_eligibility_and_partial_allocation(self):
        class Partial:
            def __init__(self, *, max_tokens, skip_entry_sync):
                self.max_tokens = max_tokens
                self.skip_entry_sync = skip_entry_sync

            def prebuild(self, *, hidden_size, dtype):
                self.width = hidden_size
                return True

        with torch.device("meta"):
            head = VanillaMarkov(vocab_size=262144, markov_rank=256).bfloat16()
        indices = SimpleNamespace(
            org_vocab_start_index=7 * 32768, org_vocab_end_index=262144
        )
        lm = SimpleNamespace(
            tp_size=8,
            tp_group=self.group,
            use_attn_tp_group=False,
            quant_method=None,
            org_vocab_size=262144,
            num_embeddings_padded=262144,
            num_embeddings_per_partition=32768,
            shard_indices=indices,
            weight=SimpleNamespace(
                is_cuda=True,
                device=torch.device("meta"),
                shape=(32768, 8192),
                dtype=torch.bfloat16,
            ),
        )
        full = SimpleNamespace(
            initialized=True, group=self.group, gatherer=object(), max_rows=96
        )
        sampler = SimpleNamespace(
            model=_Model(markov_head=head, lm_head=lm, _ergo_draft_gather=full),
            gamma=8,
            max_bs=12,
            sample_from_anchor=True,
            greedy_draft=False,
            sharded_accept=False,
            _markov_walker=None,
            _tp_sync=SpecTpSync(self.group),
            _noise=DraftNoise(
                key=draft_noise_key(42), offset=torch.zeros(1, dtype=torch.int64)
            ),
        )
        config = CudaGraphConfig(
            decode=PhaseConfig(
                backend=Backend.FULL, bs=[1, 3, 4, 6, 9, 12, 14, 32, 36, 40, 64, 68]
            )
        )
        create = proposal.ErgoShardedProposal.create
        with (
            get_exec().graph.override(cuda_graph_config=config),
            patch.object(torch.distributed, "all_reduce") as vote,
            patch.object(proposal, "MultimemAllGatherer", Partial),
        ):
            state = create(sampler)
            self.assertEqual(state.buckets, (1, 3, 4, 6, 12))
            self.assertEqual(state.scratch.shape, (12, 8, 32768))
            self.assertIs(state.gather.full, full.gatherer)
            self.assertFalse(state.gather.partial.skip_entry_sync)
            self.assertEqual(state.gather.partial.width, 12 * 128)
            self.assertIs(state.head.markov_w2, head.markov_w2)
            # A large graph can use the existing dense verifier only if
            # the full gather can hold all eight draft rows per request.
            sampler.max_bs = 68
            self.assertIsNone(create(sampler))
            full.max_rows = 68 * 8
            wide = create(sampler)
            self.assertEqual(wide.buckets, (1, 3, 4, 6, 12, 14, 32, 40, 64))
            self.assertEqual(wide.scratch.shape, (64, 8, 32768))
            self.assertEqual(wide.gather.partial.width, 64 * 128)
            with model_capture_mode():
                self.assertTrue(wide.supports(64))
                for bs in (2, 9, 36, 68):
                    self.assertFalse(wide.supports(bs))

            # A missing bucket on one rank must disable it on every rank.
            def omit_largest(t, **kwargs):
                if t.numel() > 1:
                    t[-1] = 0

            vote.side_effect = omit_largest
            narrowed = create(sampler)
            self.assertEqual(narrowed.buckets, wide.buckets[:-1])
            self.assertEqual(narrowed.scratch.shape, (40, 8, 32768))
            vote.side_effect = None
            indices.org_vocab_start_index = 0
            self.assertIsNone(create(sampler))
            indices.org_vocab_start_index = 7 * 32768
            head.bias_quant_dtype = "mxfp8"
            self.assertIsNone(create(sampler))
            head.bias_quant_dtype = None

            # A peer can disagree on the key even when its layout matches.
            def different_key(t, **kwargs):
                t[3] -= 1

            vote.side_effect = different_key
            self.assertIsNone(create(sampler))
            # Another rank failed the independent candidate buffer allocation.
            votes = iter((True, True, False))

            def reduce(t, **kwargs):
                if not next(votes):
                    t.zero_()

            vote.side_effect = reduce
            self.assertIsNone(create(sampler))


if __name__ == "__main__":
    unittest.main()
