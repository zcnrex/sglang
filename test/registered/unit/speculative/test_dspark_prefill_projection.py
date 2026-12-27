"""A DSpark prefill may project before TP gather only for the matching KV write."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.models import ergo
from sglang.srt.speculative.dspark_components import dspark_worker_v2 as worker
from sglang.srt.speculative.dspark_components.dspark_kv_inject import PrefillPlacement
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _Worker(SimpleNamespace):
    _on_prefill_target_hidden = worker.DSparkWorkerV2._on_prefill_target_hidden
    _draft_context = staticmethod(nullcontext)
    _target_hidden_projection_enabled = False
    _draft_is_moe = False
    draft_kv_ring = None


class TestDSparkPrefillProjection(CustomTestCase):
    def setUp(self):
        self.batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            capture_hidden_mode=CaptureHiddenMode.FULL,
            return_hidden_states=False,
            return_hidden_states_before_norm=False,
            return_pooled_hidden_states=False,
            token_indices_to_pool=None,
            multi_item_delimiter_indices=None,
            defer_logits_to_eager=False,
            full_prefill_cuda_graph_capture=False,
            encoder_swa_replay=False,
            encoder_swa_compress_rows=None,
            extend_num_tokens=2048,
            seq_lens=torch.tensor([2048]),
        )
        self.model = SimpleNamespace(
            config=SimpleNamespace(hidden_size=2), _local_aux_logged=False
        )
        self.projected_rows = []

    def project(self, x):
        self.projected_rows.append(len(x))
        return x[:, :2] + x[:, -2:]

    def test_fc_padding_and_kv_handoff(self):
        # FC padding is private to each rank and must never become a KV row.
        positions = torch.arange(2048)
        placement = PrefillPlacement(positions, positions, None, None, None)
        group = SimpleNamespace(world_size=8, rank_in_group=7)
        shard = ergo._SeqShard(2048, group)
        local = torch.arange(shard.rows * 2).reshape(-1, 2).to(torch.bfloat16)
        captures = [local + i for i in range(5)]
        packed = torch.cat(captures, dim=1)
        kv = []

        def gather(out, x):
            out.zero_()
            out[shard.first_row :] = x

        group.all_gather_into_tensor = gather

        def forward(batch, **kwargs):
            _, hidden = shard.gather_prefill_outputs(self.model, local, captures, batch)
            return SimpleNamespace(
                logits_output=LogitsProcessorOutput(None, hidden[:]),
                next_token_ids=torch.tensor([1]),
            )

        def inject(placement, *, target_hidden, target_hidden_is_projected, **kwargs):
            h = (
                target_hidden
                if target_hidden_is_projected
                else self.project(target_hidden)
            )
            kv.append(h)

        target = SimpleNamespace(
            dspark_prefill_projection=lambda project, n: ergo._LocalAuxProjection(
                self.model, n, project
            )
        )
        w = _Worker(
            target_worker=SimpleNamespace(
                model_runner=SimpleNamespace(model=target),
                forward_batch_generation=forward,
            ),
            draft_model=self.project,
            _kv_injector=SimpleNamespace(
                place_prefill=lambda batch: placement,
                draft_model_runner=SimpleNamespace(token_to_kv_pool=None),
                inject_prefill=inject,
            ),
            _tp_sync=SimpleNamespace(sync=lambda *args: None),
        )
        with (
            envs.SGLANG_RAGGED_VERIFY_MODE.override("static"),
            patch.object(
                worker,
                "get_disagg",
                return_value=SimpleNamespace(disaggregation_mode="null"),
            ),
        ):
            for enabled, capture, expected in [
                (False, False, 2048),
                (True, False, 512),
                (True, True, 2048),
                (True, False, 512),
            ]:
                self.batch.return_hidden_states = capture
                with envs.SGLANG_OPT_ERGO_LOCAL_AUX.override(enabled):
                    self.projected_rows.clear()
                    out = worker.DSparkWorkerV2._forward_prefill(w, self.batch, None)
                self.assertIsNone(out.logits_output.hidden_states)
                self.assertIsNone(ergo._local_aux.get())
                self.assertEqual(self.projected_rows, [expected])
                self.assertEqual(len(kv[-1]), len(positions))
                expected_tail = packed[:, :2] + packed[:, -2:]
                torch.testing.assert_close(
                    kv[-1][shard.first_row :], expected_tail[: shard.num_real_rows]
                )
                torch.testing.assert_close(kv[-1], kv[0])
            # A custom observer consumes the original concatenated captures.
            observed = []
            self.batch.return_hidden_states = False
            with (
                envs.SGLANG_OPT_ERGO_LOCAL_AUX.override(True),
                patch.object(
                    w, "_on_prefill_target_hidden", lambda batch, x: observed.append(x)
                ),
            ):
                worker.DSparkWorkerV2._forward_prefill(w, self.batch, None)
            torch.testing.assert_close(observed[0][shard.first_row :], packed)
            torch.testing.assert_close(kv[-1], kv[0])

    def test_unmatched_layout_and_scope_cleanup(self):
        group = SimpleNamespace(world_size=8, rank_in_group=0)
        group.all_gather_into_tensor = lambda out, x: out.copy_(x.repeat(8, 1))
        projection = ergo._LocalAuxProjection(self.model, 2048, self.project)
        shard = ergo._SeqShard(2048, group)
        x = torch.ones(shard.rows, 2, dtype=torch.bfloat16)
        for changes in [
            {"capture_hidden_mode": CaptureHiddenMode.LAST},
            {"encoder_swa_replay": True},
            {"defer_logits_to_eager": True},
            {"token_indices_to_pool": [torch.tensor([0])]},
            {"extend_num_tokens": 2047},
            {"forward_mode": ForwardMode.MIXED},
            {"return_hidden_states_before_norm": True},
        ]:
            with self.subTest(changes=changes):
                batch = SimpleNamespace(**(vars(self.batch) | changes))
                _, raw = projection.gather(shard, x, [x] * 5, batch)
                self.assertEqual(raw.shape, (2048, 10))
                self.assertFalse(projection.consume(LogitsProcessorOutput(None, raw)))
        # A replay skips the model body. An inner failure must restore its caller.
        with projection.scope():
            other = ergo._LocalAuxProjection(self.model, 2047, self.project)
            with self.assertRaisesRegex(RuntimeError, "interrupted"), other.scope():
                raise RuntimeError("interrupted")
            self.assertIs(ergo._local_aux.get(), projection)
        self.assertFalse(projection.consume(LogitsProcessorOutput(None, x)))
        _, folded = projection.gather(shard, x, [x] * 5, self.batch)
        with self.assertRaisesRegex(RuntimeError, "before KV injection"):
            projection.consume(LogitsProcessorOutput(None, folded.clone()))


if __name__ == "__main__":
    unittest.main()
