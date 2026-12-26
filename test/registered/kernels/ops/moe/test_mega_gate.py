import unittest

import torch

from sglang.kernels.ops.gemm.bf16_fp32 import linear_bf16_fp32
from sglang.kernels.ops.moe.mega_gate import bf16_mega_gate, bf16_mega_gate_sm103_jit
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="4-gpu-b200")
register_cuda_ci(est_time=30, stage="base-c", runner_config="2-gpu-gb300")


class TestMegaGate(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
            raise unittest.SkipTest("MegaGate requires SM10x")

    @staticmethod
    def _reference(
        x, weight, top_k, bias, image_bias, image_mask, valid_mask, hash_ids
    ):
        x = torch.where(valid_mask[:, None], x, 0)
        scores = torch.log1p(torch.exp(linear_bf16_fp32(x, weight))).sqrt()
        if hash_ids is not None:
            ids = hash_ids
        else:
            row_bias = (
                torch.where(image_mask[:, None], image_bias, bias)
                if image_mask is not None
                else bias
            )
            ids = (scores + row_bias).topk(top_k, dim=-1).indices
        weights = scores.gather(1, ids)
        weights = weights / (weights.sum(-1, keepdim=True) + 1e-20) * 1.5
        return weights.masked_fill(~valid_mask[:, None], 0), ids.masked_fill(
            ~valid_mask[:, None], -1
        )

    def _assert_routes_close(self, actual, expected):
        actual_weights, actual_ids = actual
        expected_weights, expected_ids = expected
        actual_ids, order = actual_ids.sort(dim=-1)
        actual_weights = actual_weights.gather(1, order)
        expected_ids, order = expected_ids.sort(dim=-1)
        expected_weights = expected_weights.gather(1, order)
        torch.testing.assert_close(actual_ids, expected_ids)
        torch.testing.assert_close(
            actual_weights, expected_weights, rtol=1e-3, atol=1e-4
        )

    def test_routing_and_cuda_graph_replay(self):
        torch.manual_seed(42)
        for num_experts, top_k in ((384, 6), (128, 6)):
            for tokens in (1, 17, 512):
                for routing in ("text", "image", "hash"):
                    with self.subTest(
                        num_experts=num_experts, tokens=tokens, routing=routing
                    ):
                        x = torch.randn(
                            (tokens, 5120), device="cuda", dtype=torch.bfloat16
                        )
                        weight = (
                            torch.randn(
                                (num_experts, 5120), device="cuda", dtype=torch.bfloat16
                            )
                            * 0.001
                        )
                        bias = torch.arange(num_experts, device="cuda").float() * 0.25
                        image_bias = bias.flip(0) if routing == "image" else None
                        image_mask = (
                            torch.zeros(tokens, device="cuda", dtype=torch.bool)
                            if routing == "image"
                            else None
                        )
                        hash_ids = (
                            torch.arange(top_k, device="cuda")
                            .expand(tokens, -1)
                            .clone()
                            if routing == "hash"
                            else None
                        )
                        valid_mask = torch.ones(tokens, device="cuda", dtype=torch.bool)

                        def run():
                            return bf16_mega_gate(
                                x,
                                weight,
                                top_k,
                                routed_scaling_factor=1.5,
                                ep_rank=0,
                                bias=bias,
                                image_bias=image_bias,
                                image_token_mask=image_mask,
                                valid_token_mask=valid_mask,
                                hash_topk_ids=hash_ids,
                            )

                        stream = torch.cuda.Stream()
                        stream.wait_stream(torch.cuda.current_stream())
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.stream(stream):
                            for _ in range(3):
                                run()
                            with torch.cuda.graph(graph, stream=stream):
                                actual = run()
                        torch.cuda.current_stream().wait_stream(stream)
                        for valid_rows, padding in (
                            (tokens, float("nan")),
                            (tokens // 2, float("nan")),
                            (0, float("inf")),
                            (tokens, float("nan")),
                        ):
                            x.normal_()
                            valid_mask.copy_(
                                torch.arange(tokens, device="cuda") < valid_rows
                            )
                            x[valid_rows:] = padding
                            if image_mask is not None:
                                image_mask.logical_not_()
                            if hash_ids is not None:
                                hash_ids.copy_(
                                    torch.arange(top_k, device="cuda")
                                    .expand(tokens, -1)
                                    .roll(1, dims=-1)
                                )
                            expected = self._reference(
                                x,
                                weight,
                                top_k,
                                bias,
                                image_bias,
                                image_mask,
                                valid_mask,
                                hash_ids,
                            )
                            graph.replay()
                            self._assert_routes_close(actual, expected)

    def test_high_m_boundaries_eplb_and_fallback(self):
        torch.manual_seed(123)
        cases = (
            (384, 6, (192, 193, 256, 257, 288, 384, 512, 645, 768, 960, 1024, 1025)),
            (384, 8, (288, 768)),
            (128, 3, (24, 192, 288, 768, 960, 1024, 1025)),
        )
        for num_experts, top_k, token_counts in cases:
            weight = (
                torch.randn((num_experts, 5120), device="cuda", dtype=torch.bfloat16)
                * 0.001
            )
            bias = torch.arange(num_experts, device="cuda").float() * 0.25
            image_bias = bias.flip(0)
            logical_count = torch.where(
                torch.arange(num_experts, device="cuda") % 2 == 0, 2, 1
            ).to(torch.int32)
            to_phys_i32 = torch.stack(
                [
                    torch.arange(num_experts, device="cuda", dtype=torch.int32),
                    (
                        torch.arange(num_experts, device="cuda", dtype=torch.int32)
                        + num_experts
                    ),
                ],
                dim=-1,
            ).contiguous()
            to_phys_i64 = to_phys_i32.to(torch.int64)

            for tokens in token_counts:
                with self.subTest(num_experts=num_experts, top_k=top_k, tokens=tokens):
                    x_padded = torch.randn(
                        (tokens, 5136), device="cuda", dtype=torch.bfloat16
                    )
                    x = (
                        x_padded[:, :5120]
                        if tokens <= 1024
                        else x_padded[:, :5120].contiguous()
                    )
                    valid_mask = torch.arange(tokens, device="cuda") < max(
                        1, tokens - tokens // 5
                    )
                    x[~valid_mask] = float("nan")
                    image_mask = (torch.arange(tokens, device="cuda") % 3) == 0

                    ref_w, ref_ids = self._reference(
                        x,
                        weight,
                        top_k,
                        bias,
                        image_bias,
                        image_mask,
                        valid_mask,
                        None,
                    )
                    ep_rank = 3
                    tok_idx = torch.arange(tokens, device="cuda", dtype=torch.int64)[
                        :, None
                    ]
                    safe_ids = ref_ids.clamp(min=0)
                    cnt = logical_count[safe_ids].to(torch.int64)
                    slot = torch.where(cnt > 1, (ep_rank + tok_idx * 23333) % cnt, 0)
                    ref_phys = to_phys_i64[safe_ids, slot].masked_fill(
                        ~valid_mask[:, None], -1
                    )

                    phys_maps = (
                        (to_phys_i32, to_phys_i64) if tokens <= 1024 else (to_phys_i32,)
                    )
                    for to_phys in phys_maps:
                        actual = bf16_mega_gate(
                            x,
                            weight,
                            top_k,
                            routed_scaling_factor=1.5,
                            ep_rank=ep_rank,
                            bias=bias,
                            image_bias=image_bias,
                            image_token_mask=image_mask,
                            valid_token_mask=valid_mask,
                            to_physical_map=to_phys,
                            logical_count=logical_count,
                        )
                        self._assert_routes_close(actual, (ref_w, ref_phys))

    def test_sm103_fast_mega_gate_opt_in_alignment_and_log1p(self):
        from types import SimpleNamespace
        from unittest import mock

        from sglang.kernels.arch import current_arch
        from sglang.kernels.ops.moe import mega_gate as mg
        from sglang.srt.environ import envs

        if not current_arch().is_sm(10, 3):
            raise unittest.SkipTest("fast_mega_gate_sm103 requires SM103")

        torch.manual_seed(7)
        num_experts, top_k = 384, 6
        weight = (
            torch.randn((num_experts, 5120), device="cuda", dtype=torch.bfloat16)
            * 0.001
        )
        bias_buf = (
            torch.arange(num_experts + 1, device="cuda", dtype=torch.float32) * 0.1
        )
        bias_misaligned = bias_buf[1:]
        assert bias_misaligned.is_contiguous() and bias_misaligned.data_ptr() % 16 != 0

        real_jit = mg._jit_sm103_fast_mega_gate
        jit_launches = []

        def _spy():
            mod = real_jit()

            def _run(*args, **kwargs):
                launched = bool(mod.run(*args, **kwargs))
                jit_launches.append(launched)
                return launched

            return SimpleNamespace(run=_run)

        with (
            envs.SGLANG_OPT_SM103_FAST_MEGA_GATE.override(True),
            mock.patch.object(mg, "_jit_sm103_fast_mega_gate", side_effect=_spy),
        ):
            for tokens in (1, 192, 193, 288, 512):
                x = torch.randn((tokens, 5120), device="cuda", dtype=torch.bfloat16)
                valid_mask = torch.ones(tokens, device="cuda", dtype=torch.bool)
                before = len(jit_launches)
                actual = bf16_mega_gate(
                    x,
                    weight,
                    top_k,
                    routed_scaling_factor=1.5,
                    ep_rank=0,
                    bias=bias_misaligned,
                    valid_token_mask=valid_mask,
                )
                self.assertEqual(jit_launches[before:], [True])
                expected = self._reference(
                    x, weight, top_k, bias_misaligned, None, None, valid_mask, None
                )
                self._assert_routes_close(actual, expected)

            # Out-of-range tokens=1025 must fall back to DeepGEMM.
            x_big = torch.randn((1025, 5120), device="cuda", dtype=torch.bfloat16)
            valid_big = torch.ones(1025, device="cuda", dtype=torch.bool)
            before = len(jit_launches)
            actual_big = bf16_mega_gate(
                x_big,
                weight,
                top_k,
                routed_scaling_factor=1.5,
                ep_rank=0,
                bias=bias_misaligned,
                valid_token_mask=valid_big,
            )
            self.assertEqual(jit_launches[before:], [])
            expected_big = self._reference(
                x_big, weight, top_k, bias_misaligned, None, None, valid_big, None
            )
            self._assert_routes_close(actual_big, expected_big)

            # Verify explicit SM103 JIT backend across boundaries, EPLB, and graph replay.
            image_bias = bias_misaligned.flip(0).contiguous()
            logical_count = torch.where(
                torch.arange(num_experts, device="cuda") % 2 == 0, 2, 1
            ).to(torch.int32)
            to_phys_i32 = torch.stack(
                [
                    torch.arange(num_experts, device="cuda", dtype=torch.int32),
                    torch.arange(num_experts, device="cuda", dtype=torch.int32)
                    + num_experts,
                ],
                dim=-1,
            ).contiguous()
            to_phys_i64 = to_phys_i32.to(torch.int64)
            for tokens in (192, 193, 256, 257, 288, 384, 512, 645, 768, 960, 1024):
                with self.subTest(sm103_jit_tokens=tokens):
                    x_b = torch.randn(
                        (tokens, 5136), device="cuda", dtype=torch.bfloat16
                    )[:, :5120]
                    valid_b = torch.arange(tokens, device="cuda") < max(
                        1, tokens - tokens // 5
                    )
                    x_b[~valid_b] = float("nan")
                    image_mask_b = (torch.arange(tokens, device="cuda") % 3) == 0
                    ref_w, ref_ids = self._reference(
                        x_b,
                        weight,
                        top_k,
                        bias_misaligned,
                        image_bias,
                        image_mask_b,
                        valid_b,
                        None,
                    )
                    ep_rank = 3
                    tok_idx = torch.arange(tokens, device="cuda", dtype=torch.int64)[
                        :, None
                    ]
                    safe_ids = ref_ids.clamp(min=0)
                    cnt = logical_count[safe_ids].to(torch.int64)
                    slot = torch.where(cnt > 1, (ep_rank + tok_idx * 23333) % cnt, 0)
                    ref_phys = to_phys_i64[safe_ids, slot].masked_fill(
                        ~valid_b[:, None], -1
                    )
                    for to_phys in (to_phys_i32, to_phys_i64):
                        before = len(jit_launches)
                        actual = bf16_mega_gate_sm103_jit(
                            x_b,
                            weight,
                            top_k,
                            routed_scaling_factor=1.5,
                            ep_rank=ep_rank,
                            bias=bias_misaligned,
                            image_bias=image_bias,
                            image_token_mask=image_mask_b,
                            valid_token_mask=valid_b,
                            to_physical_map=to_phys,
                            logical_count=logical_count,
                        )
                        self.assertEqual(jit_launches[before:], [True])
                        self._assert_routes_close(actual, (ref_w, ref_phys))

            for tokens in (17, 512):
                x_g = torch.randn((tokens, 5120), device="cuda", dtype=torch.bfloat16)
                valid_g = torch.ones(tokens, device="cuda", dtype=torch.bool)
                image_mask_g = torch.zeros(tokens, device="cuda", dtype=torch.bool)

                def _run_graph():
                    return bf16_mega_gate_sm103_jit(
                        x_g,
                        weight,
                        top_k,
                        routed_scaling_factor=1.5,
                        ep_rank=0,
                        bias=bias_misaligned,
                        image_bias=image_bias,
                        image_token_mask=image_mask_g,
                        valid_token_mask=valid_g,
                    )

                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                graph = torch.cuda.CUDAGraph()
                before = len(jit_launches)
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        _run_graph()
                    with torch.cuda.graph(graph, stream=stream):
                        actual_g = _run_graph()
                torch.cuda.current_stream().wait_stream(stream)
                self.assertTrue(len(jit_launches) > before)
                self.assertTrue(all(jit_launches[before:]))
                for valid_rows in (tokens, tokens // 2, 0, tokens):
                    x_g.normal_()
                    valid_g.copy_(torch.arange(tokens, device="cuda") < valid_rows)
                    x_g[valid_rows:] = float("nan")
                    image_mask_g.logical_not_()
                    expected_g = self._reference(
                        x_g,
                        weight,
                        top_k,
                        bias_misaligned,
                        image_bias,
                        image_mask_g,
                        valid_g,
                        None,
                    )
                    graph.replay()
                    self._assert_routes_close(actual_g, expected_g)

            # Verify strongly negative logits (~-90) preserve normal sqrt(softplus(x))
            # weights without collapsing distinct experts into ties.
            x_neg = torch.full((4, 5120), -1.0, device="cuda", dtype=torch.bfloat16)
            neg_scale = torch.linspace(
                90.0, 80.0, num_experts, device="cuda", dtype=torch.float32
            )
            w_neg = (
                (neg_scale / 5120.0)[:, None]
                .expand(num_experts, 5120)
                .to(torch.bfloat16)
                .contiguous()
            )
            valid_neg = torch.ones(4, device="cuda", dtype=torch.bool)
            zero_bias = torch.zeros(num_experts, device="cuda", dtype=torch.float32)
            for tokens_neg in (4, 256):
                x_n = x_neg[:1].expand(tokens_neg, 5120).contiguous()
                valid_n = torch.ones(tokens_neg, device="cuda", dtype=torch.bool)
                before = len(jit_launches)
                actual_neg = bf16_mega_gate_sm103_jit(
                    x_n,
                    w_neg,
                    top_k,
                    routed_scaling_factor=1.5,
                    ep_rank=0,
                    bias=zero_bias,
                    valid_token_mask=valid_n,
                )
                self.assertEqual(jit_launches[before:], [True])
                self.assertTrue(torch.all(actual_neg[0] > 0.0).item())
                expected_neg = self._reference(
                    x_n, w_neg, top_k, zero_bias, None, None, valid_n, None
                )
                self._assert_routes_close(actual_neg, expected_neg)

            # Uniform -90 logits must keep strictly positive weights matching reference
            # (including the +1e-20 normalization epsilon at ~2.86e-20 score scale).
            w_neg90 = torch.full(
                (num_experts, 5120), 90.0 / 5120.0, device="cuda", dtype=torch.bfloat16
            )
            before = len(jit_launches)
            neg90_w, _ = bf16_mega_gate_sm103_jit(
                x_neg,
                w_neg90,
                top_k,
                routed_scaling_factor=1.5,
                ep_rank=0,
                bias=zero_bias,
                valid_token_mask=valid_neg,
            )
            self.assertEqual(jit_launches[before:], [True])
            self.assertTrue(torch.all(neg90_w > 0.0).item())
            expected_neg90_w, _ = self._reference(
                x_neg, w_neg90, top_k, zero_bias, None, None, valid_neg, None
            )
            torch.testing.assert_close(neg90_w, expected_neg90_w, rtol=1e-3, atol=1e-4)

            # Unmasked positive NaN expert must rank last (matching DeepGEMM) and never
            # poison top-k selection or normalization.
            nan_expert = 17
            w_nan = weight.clone()
            w_nan[nan_expert].fill_(float("nan"))
            for tokens_nan in (4, 256):
                x_nan = torch.randn(
                    (tokens_nan, 5120), device="cuda", dtype=torch.bfloat16
                )
                valid_nan = torch.ones(tokens_nan, device="cuda", dtype=torch.bool)
                before = len(jit_launches)
                nan_w, nan_ids = bf16_mega_gate_sm103_jit(
                    x_nan,
                    w_nan,
                    top_k,
                    routed_scaling_factor=1.5,
                    ep_rank=0,
                    bias=zero_bias,
                    valid_token_mask=valid_nan,
                )
                self.assertEqual(jit_launches[before:], [True])
                self.assertFalse((nan_ids == nan_expert).any().item())
                self.assertTrue(torch.isfinite(nan_w).all().item())
                torch.testing.assert_close(
                    nan_w.sum(dim=-1),
                    torch.full((tokens_nan,), 1.5, device="cuda", dtype=torch.float32),
                    rtol=1e-3,
                    atol=1e-3,
                )


if __name__ == "__main__":
    unittest.main()
