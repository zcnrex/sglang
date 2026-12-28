"""Check static DSpark vocabulary layout and all-rank fallback before capture."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.configs.ergo import ErgoConfig
from sglang.srt.distributed.device_communicators import symm_workspace
from sglang.srt.environ import envs
from sglang.srt.layers.communication import ergo_logits
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.runtime_context import get_exec, get_parallel, get_spec, reset_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, publish_build_topology

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestErgoMulticastLogits(CustomTestCase):
    def setUp(self):
        publish_build_topology(
            tp_size=8, ep_size=8, shared_experts_tp_size=8, enable_fp32_lm_head=True
        )
        self.addCleanup(reset_context)
        self.enterContext(envs.SGLANG_RAGGED_VERIFY_MODE.override("static"))
        self.enterContext(
            get_spec().override(
                speculative_algorithm="DSPARK", speculative_num_draft_tokens=9
            )
        )
        self.group = SimpleNamespace(world_size=8, rank_in_group=0, cpu_group=object())
        self.enterContext(get_parallel().override(tp_group=self.group))

    def test_graph_eligibility(self):
        create = ergo_logits.ErgoGraphLogitsGather.create
        self.assertIsNotNone(create(draft=False))
        for scope in (
            envs.SGLANG_RAGGED_VERIFY_MODE.override("compact"),
            get_spec().override(speculative_algorithm="DFLASH"),
            get_spec().override(speculative_num_draft_tokens=8),
            get_parallel().override(
                tp_size=4,
                attn_tp_size=4,
                moe_ep_size=4,
                tp_group=SimpleNamespace(world_size=4),
            ),
            get_parallel().override(lm_head_vp_size=2),
        ):
            with scope:
                self.assertIsNone(create(draft=False))
                self.assertIsNone(create(draft=True))

    def test_target_opt_in(self):
        with envs.SGLANG_OPT_ERGO_MULTICAST_LOGITS.override(False):
            self.assertIsNone(LogitsProcessor(ErgoConfig())._ergo_verify_gather)
        with envs.SGLANG_OPT_ERGO_MULTICAST_LOGITS.override(True):
            self.assertIsNotNone(LogitsProcessor(ErgoConfig())._ergo_verify_gather)
            other = SimpleNamespace(vocab_size=262144, model_type="other")
            self.assertIsNone(LogitsProcessor(other)._ergo_verify_gather)
            self.assertIsNone(
                LogitsProcessor(ErgoConfig(vocab_size=123))._ergo_verify_gather
            )

    def test_transport_bits_and_views(self):
        # Simulate a rank-major gather of whole words, including misaligned
        # and strided inputs. Floats with noncanonical NaNs must survive too.
        def gather(local):
            self.assertEqual(local.dtype, torch.bfloat16)
            self.assertTrue(local.is_contiguous())
            self.assertEqual(local.data_ptr() % 16, 0)
            return torch.cat([local.roll(i * words, 1) for i in range(8)], dim=1)

        for draft in (False, True):
            path = ergo_logits.ErgoGraphLogitsGather.create(draft=draft)
            path.gatherer = gather
            storage = torch.empty((2, 64), dtype=path.dtype)
            words = storage.element_size() // 2
            storage.view(torch.int16).random_(-32768, 32768)
            storage[:, 3:7] = storage.new_tensor(
                [float("inf"), float("-inf"), float("nan"), -0.0]
            )
            for local in (
                storage,
                storage[:, 1::2],
                storage.view(-1)[1:65].view(2, 32),
            ):
                expected = torch.cat([local.roll(i, 1) for i in range(8)], dim=1)
                actual = path._gather_words(local)
                self.assertEqual(actual.dtype, local.dtype)
                self.assertTrue(
                    torch.equal(actual.view(torch.int16), expected.view(torch.int16))
                )

    def test_collective_setup(self):
        class DeviceGather:
            def __init__(self, *, max_tokens, skip_entry_sync):
                self.rows = max_tokens
                self.skip_entry_sync = skip_entry_sync

            def prebuild(self, *, hidden_size, dtype):
                self.shape = (self.rows, 8 * hidden_size)
                self.dtype = dtype
                return True

        config = CudaGraphConfig(
            decode=PhaseConfig(backend=Backend.FULL, bs=[1, 32, 64, 128])
        )
        with (
            get_exec().graph.override(cuda_graph_config=config),
            patch.object(ergo_logits, "current_arch") as arch,
            patch.object(symm_workspace, "is_multicast_supported", return_value=True),
            patch.object(ergo_logits, "MultimemAllGatherer", DeviceGather),
            patch.object(torch.distributed, "all_reduce") as vote,
        ):
            arch.return_value.is_sm.return_value = True
            for draft, width, words in ((True, 8, 1), (False, 9, 2)):
                path = ergo_logits.ErgoGraphLogitsGather.create(draft=draft)
                local = torch.empty((width, 32768), dtype=path.dtype)
                path._prepare(local)
                self.assertEqual(path.gatherer.shape, (64 * width, 262144 * words))
                self.assertEqual(path.gatherer.dtype, torch.bfloat16)
                self.assertFalse(path.gatherer.skip_entry_sync)
                self.assertIsNone(path.try_gather(local))
            # One peer lacks the large mapping despite a successful probe.
            votes = iter((1, 0))
            vote.side_effect = lambda t, **kw: t.fill_(next(votes))
            path = ergo_logits.ErgoGraphLogitsGather.create(draft=False)
            path._prepare(local)
            self.assertTrue(path.initialized)
            self.assertIsNone(path.gatherer)


if __name__ == "__main__":
    unittest.main()
