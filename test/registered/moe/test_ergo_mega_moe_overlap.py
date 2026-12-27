"""Exercise Ergo's real stream fork, pre-dispatch and join with a local EP consumer."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=40, stage="extra-a", runner_config="1-gpu-small")


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA graphs")
class TestErgoMegaMoEOverlap(CustomTestCase):
    @torch.inference_mode()
    def test_reused_buffer_on_uneven_last_rank(self):
        """Two successive layers must consume their own routes on every replay."""
        from sglang.srt.layers.moe import ergo_mega_moe as mega
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.model_executor.runner_utils.capture_mode import (
            model_capture_mode,
        )
        from sglang.srt.models.ergo import ErgoMoEFeedForward

        ranks, capacity, hidden, top_k = 8, 16, 8192, 8
        rows = 117  # rank 7 has 12 valid rows in its 15-row slice
        group = SimpleNamespace(size=lambda: ranks, rank=lambda: ranks - 1)
        main = torch.cuda.Stream()
        side = torch.cuda.Stream()

        def allocate(width, dtype):
            return torch.empty(capacity, width, dtype=dtype, device="cuda")

        buf = SimpleNamespace(
            num_max_tokens_per_rank=capacity,
            x=allocate(hidden, torch.int8),
            x_sf=allocate(hidden // 128, torch.int32),
            topk_idx=allocate(top_k, torch.int64),
            topk_weights=allocate(top_k, torch.float32),
            gathered_y=torch.empty(
                ranks * capacity, hidden, device="cuda", dtype=torch.bfloat16
            ),
        )
        main.wait_stream(torch.cuda.current_stream())

        def topk(_, logits, *, num_token_non_padded):
            self.assertEqual(torch.cuda.current_stream(), side)
            weights, ids = logits.topk(top_k)
            return SimpleNamespace(topk_weights=weights, topk_ids=ids)

        layer = SimpleNamespace(
            use_mega_moe=True,
            route_stream=side,
            _should_combine_shared=lambda *_: False,
            shared_up_proj=lambda x: (x, None),
            shared_down_proj=lambda y, **kwargs: (y, None),
            compute_router_logits=lambda x: x[:, :256].float(),
            topk_router=topk,
            experts=SimpleNamespace(_mega_moe_weights_built=True, top_k=top_k),
        )

        def consume(_, buf, y):
            # Stand in for distributed MegaMoE. Snapshot the route weights
            # immediately so a missing join can expose the previous layer.
            self.assertEqual(torch.cuda.current_stream(), main)
            y[:capacity, :top_k].copy_(buf.topk_weights)

        batch = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
        with (
            torch.cuda.stream(main),
            patch.object(mega, "_ep_group", return_value=group),
            patch.object(mega, "_get_ergo_mega_moe_buffer", return_value=(buf, (1, 1))),
            patch.object(mega, "_launch", consume),
            model_capture_mode(),
        ):
            x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)

            def forward():
                outputs = []
                for h in (x, -x):
                    _, routed = ErgoMoEFeedForward.forward_parts(layer, h, batch)
                    outputs.append(routed[:capacity, :top_k].clone())
                return outputs

            for _ in range(3):
                forward()
            main.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=main):
                actual = forward()
            for _ in range(3):
                x.normal_()
                graph.replay()
                for h, got in zip((x, -x), actual):
                    expected = torch.zeros_like(got)
                    expected[:12] = h[105:, :256].float().topk(top_k).values
                    torch.testing.assert_close(got, expected, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
