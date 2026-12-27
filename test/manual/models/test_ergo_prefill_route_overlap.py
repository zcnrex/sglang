"""CPU protocol tests for the event shared by a breakable graph segment."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

# ruff: noqa: E402
from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.srt.layers import linear
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    BreakableCUDAGraph,
    BreakableCUDAGraphCapture,
    enable_breakable_cuda_graph,
    use_breakable_capture_recorder,
)
from sglang.srt.model_executor.runner_utils.prefill_graph import prefill_graph_scope
from sglang.srt.models import ergo


class TestPrefillRouteOverlap(CustomTestCase):
    def setUp(self):
        self.device = torch.device("meta")
        self.group = NS(world_size=8, rank_in_group=0)
        self.parallel = NS(
            attn_tp_size=8,
            moe_ep_size=8,
            shared_experts_tp_size=8,
            attn_tp_rank=0,
            moe_ep_rank=0,
            attn_tp_group=self.group,
        )
        # Real projection layouts on meta, with hardware and the external
        # distributed workspace represented by their capture-time metadata.
        with (
            torch.device("meta"),
            patch.object(linear, "_resolve_linear_group", return_value=self.group),
        ):
            kwargs = dict(
                bias=False, params_dtype=torch.bfloat16, parallel_group="attn_tp"
            )
            up = linear.ColumnParallelLinear(8192, 8192, **kwargs)
            down = linear.RowParallelLinear(
                8192, 8192, use_dp_attention_reduce=True, **kwargs
            )
            router = ergo.TopK(
                8,
                layer_id=1,
                is_draft=False,
                scoring_func="sigmoid",
                shared_experts=SharedExpertsConfig(),
            )
            router.topk_config._sigmoid_pad_mask_eligible = True
            count = torch.tensor([127], dtype=torch.int32)
            self.batch = ergo.ForwardBatch(
                forward_mode=ergo.ForwardMode.EXTEND,
                batch_size=1,
                input_ids=torch.empty(128),
                req_pool_indices=torch.empty(1),
                seq_lens=torch.empty(1),
                out_cache_loc=torch.empty(128),
                seq_lens_sum=128,
                num_token_non_padded=count,
            )
        self.buf = NS(
            num_max_tokens_per_rank=16, mma_type="fp8xfp4", gathered_y=down.weight
        )
        self.layer = NS(
            route_stream=NS(device=self.device),
            use_mega_moe=True,
            shard_shared_expert=True,
            shared_up_proj=up,
            shared_down_proj=down,
            topk_router=router,
            experts=NS(top_k=8, num_experts=256, intermediate_size_per_partition=4096),
        )
        self.layer.compute_router_logits = (
            ergo.ErgoMoEFeedForward.compute_router_logits.__get__(self.layer)
        )
        self.hidden = NS(
            shape=(128, 8192),
            dtype=torch.bfloat16,
            device=self.device,
            is_cuda=True,
            is_contiguous=lambda: True,
        )
        stream = NS(record_event=lambda: self.capture._current_graph)
        self.capture = BreakableCUDAGraphCapture(BreakableCUDAGraph(), stream=stream)
        self.capture._current_graph = object()
        self.enterContext(prefill_graph_scope(full_graph=False))
        self.enterContext(
            forward_context(ForwardContext(None), forward_batch=self.batch)
        )
        self.enterContext(
            patch.object(ergo, "get_parallel", return_value=self.parallel)
        )
        self.enterContext(
            patch.object(ergo, "get_forward", return_value=NS(sp_active=False))
        )
        self.enterContext(
            patch.object(
                ergo,
                "current_arch",
                return_value=NS(is_sm=lambda m, n: (m, n) == (10, 3)),
            )
        )
        self.enterContext(
            patch.object(ergo, "get_ergo_mega_moe_buffer", return_value=self.buf)
        )
        self.enterContext(
            patch.object(ergo, "select_experts_hooks_enabled", return_value=False)
        )
        self.enterContext(
            patch.object(ergo, "mega_moe_uses_fp8_combine", return_value=False)
        )
        self.enterContext(
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=True)
        )
        self.enterContext(
            patch.object(
                torch.cuda,
                "current_stream",
                return_value=stream,
            )
        )

    def eligible(self):
        return ergo._can_overlap_prefill_route(self.layer, self.hidden, self.batch)

    def test_local_bounds_and_callbacks(self):
        self.assertTrue(self.eligible())
        # A smaller symmetric allocation forces a multi-chunk route.
        self.buf.num_max_tokens_per_rank -= 1
        self.assertFalse(self.eligible())
        self.buf.num_max_tokens_per_rank += 1
        with forward_context(
            ForwardContext(
                None, moe_num_token_non_padded=lambda: self.batch.num_token_non_padded
            )
        ):
            self.assertFalse(self.eligible())
        with self.layer.shared_up_proj.register_forward_pre_hook(lambda *_: None):
            self.assertFalse(self.eligible())
        self.assertTrue(self.eligible())
        self.parallel.moe_ep_rank = 1
        self.assertFalse(self.eligible())

    def test_large_prefill_graph_buckets(self):
        # Workspace ownership depends on the captured extent, even when
        # fewer rows are live on replay.
        buckets = (1920, 2040, 2176, 2304, 2560, 2816, 3200)
        self.buf.num_max_tokens_per_rank = 1024
        selected = []
        for rows in range(1793, 8193):
            self.hidden.shape = (rows, 8192)
            if self.eligible():
                selected.append(rows)
        self.assertEqual(tuple(selected), buckets)

        for rows in buckets:
            with self.subTest(rows=rows):
                self.hidden.shape = (rows, 8192)
                self.buf.num_max_tokens_per_rank = rows // 8
                self.assertTrue(self.eligible())
                self.buf.num_max_tokens_per_rank -= 1
                self.assertFalse(self.eligible())

        self.buf.num_max_tokens_per_rank = 400
        self.hidden.shape = (3200, 8192)
        with prefill_graph_scope(full_graph=True):
            self.assertFalse(self.eligible())
        with patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=False
        ):
            self.assertFalse(self.eligible())
        self.batch.attn_tp_sequence_sharded = True
        self.assertFalse(self.eligible())
        self.batch.attn_tp_sequence_sharded = False
        self.assertTrue(self.eligible())
        self.parallel.shared_experts_tp_size = 1
        self.assertFalse(self.eligible())

    def test_an_event_never_crosses_a_break(self):
        layer = self.layer
        layer._should_combine_shared = (
            ergo.ErgoMoEFeedForward._should_combine_shared.__get__(layer)
        )
        token = torch.ones(1)
        layer.shared_up_proj = lambda x: (x, None)

        def down(x, *, skip_all_reduce):
            if self.break_during_projection:
                self.capture._current_graph = object()
            return x, None

        layer.shared_down_proj = down

        # A simulated consumer can use the dependency only in the segment
        # that produced it. A missing dependency selects the serial route.
        def consume(layer, x, *, forward_batch, route_ready):
            if route_ready is not None:
                self.assertIs(route_ready, self.capture._current_graph)
            return x * (2 if route_ready is not None else 1)

        def run():
            shared, routed = ergo.ErgoMoEFeedForward.forward_parts(
                layer, token, self.batch
            )
            return (shared + routed).item()

        self.break_during_projection = False
        with (
            enable_breakable_cuda_graph(),
            ergo.envs.SGLANG_OPT_ERGO_PREFILL_ROUTE_OVERLAP.override(True),
            patch.object(ergo, "_can_overlap_prefill_route", return_value=True),
            patch.object(ergo, "relu2", lambda x, **kw: x),
            patch.object(ergo, "forward_ergo_mega_moe", consume),
        ):
            self.assertEqual(run(), 2)
            with use_breakable_capture_recorder(self.capture):
                self.assertEqual(run(), 3)
                with patch.object(torch.cuda, "current_stream", return_value=object()):
                    self.assertEqual(run(), 2)
                self.break_during_projection = True
                self.assertEqual(run(), 2)
                self.break_during_projection = False
                with ergo.envs.SGLANG_OPT_ERGO_PREFILL_ROUTE_OVERLAP.override(False):
                    self.assertEqual(run(), 2)
                self.batch.forward_mode = ergo.ForwardMode.TARGET_VERIFY
                self.assertEqual(run(), 2)


if __name__ == "__main__":
    unittest.main()
