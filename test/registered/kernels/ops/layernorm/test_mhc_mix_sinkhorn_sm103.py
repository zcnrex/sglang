"""SM103a fast mHC HC-mix and Sinkhorn decode kernel tests."""

import sys
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.arch import current_arch
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-c", runner_config="2-gpu-gb300")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.cuda is None
    or not current_arch().is_sm(10, 3),
    reason="SM103a-specific mHC HC-mix/Sinkhorn kernel requires SM103a",
)

HIDDEN = 5120
EPS = 1e-6


def _hc_mix_inputs(m: int, *, large_logits: bool = False, seed: int = 100):
    g = torch.Generator(device="cuda").manual_seed(seed + m)
    x = torch.randn((m, 4 * HIDDEN), device="cuda", dtype=torch.bfloat16, generator=g)
    w = torch.randn(
        (24, 4 * HIDDEN), device="cuda", dtype=torch.float32, generator=g
    ) * (0.2 if large_logits else 0.02)
    scale = torch.rand((3,), device="cuda", dtype=torch.float32, generator=g) * (
        3.0 if large_logits else 0.2
    )
    base = torch.randn((24,), device="cuda", dtype=torch.float32, generator=g) * (
        4.0 if large_logits else 0.1
    )
    return x, w, scale, base


def _hc_mix_fp32_ref(
    x: torch.Tensor,
    w: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    iters: int = 20,
    rms_eps: float = EPS,
    hc_eps: float = EPS,
):
    x_f32 = x.float()
    inv_rms = torch.rsqrt(x_f32.square().mean(dim=-1, keepdim=True) + rms_eps)
    mix = (x_f32 @ w.t()) * inv_rms
    pre = torch.sigmoid(mix[:, :4] * scale[0] + base[:4]) + hc_eps
    post = 2.0 * torch.sigmoid(mix[:, 4:8] * scale[1] + base[4:8])
    comb = (mix[:, 8:24] * scale[2] + base[8:24]).view(-1, 4, 4)
    comb = torch.softmax(comb, dim=-1) + hc_eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + hc_eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
    return pre, post, comb


@pytest.mark.parametrize(
    "m",
    [
        1,
        16,
        32,
        33,
        96,
        128,
        192,
        256,
        257,
        288,
        300,
        512,
        645,
        768,
        960,
        1024,
        1536,
        2047,
        2048,
    ],
)
@pytest.mark.parametrize("large_logits", [False, True])
def test_hc_mix_sinkhorn_sm103_matches_fallback(m: int, large_logits: bool):
    from sglang.kernels.ops.layernorm import mhc_mix_sinkhorn_sm103 as sm103
    from sglang.kernels.ops.layernorm.mhc import (
        hc_mix_stats_sinkhorn_bf16x3,
        split_bf16_hc_weight,
    )

    x, w, scale, base = _hc_mix_inputs(m, large_logits=large_logits)

    parts = split_bf16_hc_weight(w)
    w_packed = sm103.pack_hc_weight_sm103(parts[0], parts[1])

    with patch.object(
        sm103, "hc_mix_stats_sinkhorn_sm103", wraps=sm103.hc_mix_stats_sinkhorn_sm103
    ) as spy:
        pre_ref, post_ref, comb_ref = hc_mix_stats_sinkhorn_bf16x3(
            x, parts, scale, base, 20, EPS, EPS, decode_grid=True
        )
        spy.assert_not_called()

        pre, post, comb = hc_mix_stats_sinkhorn_bf16x3(
            x, parts, scale, base, 20, EPS, EPS, decode_grid=True, sm103_packed=w_packed
        )
        spy.assert_called_once()

    torch.testing.assert_close(pre, pre_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(post, post_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(comb, comb_ref, rtol=1e-4, atol=1e-4)

    pre_f32, post_f32, comb_f32 = _hc_mix_fp32_ref(x, w, scale, base)
    torch.testing.assert_close(pre, pre_f32, rtol=2e-4, atol=2e-4)
    torch.testing.assert_close(post, post_f32, rtol=2e-4, atol=2e-4)
    torch.testing.assert_close(comb, comb_f32, rtol=2e-4, atol=2e-4)


def test_hc_mix_sinkhorn_sm103_empty_and_above_max_fallback():
    from sglang.kernels.ops.layernorm import mhc_mix_sinkhorn_sm103 as sm103
    from sglang.kernels.ops.layernorm.mhc import (
        hc_mix_stats_sinkhorn_bf16x3,
        split_bf16_hc_weight,
    )

    x0, w, scale, base = _hc_mix_inputs(0, seed=7)
    parts = split_bf16_hc_weight(w)
    w_packed = sm103.pack_hc_weight_sm103(parts[0], parts[1])
    pre0, post0, comb0 = sm103.hc_mix_stats_sinkhorn_sm103(
        x0, w_packed, scale, base, EPS, EPS
    )
    assert pre0.shape == (0, 4)
    assert post0.shape == (0, 4)
    assert comb0.shape == (0, 4, 4)

    x_big, w_big, scale_big, base_big = _hc_mix_inputs(2049, seed=9)
    parts_big = split_bf16_hc_weight(w_big)
    w_packed_big = sm103.pack_hc_weight_sm103(parts_big[0], parts_big[1])
    with patch.object(
        sm103, "hc_mix_stats_sinkhorn_sm103", wraps=sm103.hc_mix_stats_sinkhorn_sm103
    ) as spy:
        pre_b, post_b, comb_b = hc_mix_stats_sinkhorn_bf16x3(
            x_big,
            parts_big,
            scale_big,
            base_big,
            20,
            EPS,
            EPS,
            decode_grid=True,
            sm103_packed=w_packed_big,
        )
        spy.assert_not_called()
    assert pre_b.shape == (2049, 4)
    assert post_b.shape == (2049, 4)
    assert comb_b.shape == (2049, 4, 4)


@pytest.mark.parametrize("m", [48, 960])
def test_hc_mix_sinkhorn_sm103_repack_and_cuda_graph(m: int):
    from sglang.kernels.ops.layernorm import mhc_mix_sinkhorn_sm103 as sm103
    from sglang.kernels.ops.layernorm.mhc import (
        hc_mix_stats_sinkhorn_bf16x3,
        split_bf16_hc_weight,
    )

    x, w1, scale, base = _hc_mix_inputs(m, seed=31)
    _, w2, _, _ = _hc_mix_inputs(m, seed=53)

    parts1 = split_bf16_hc_weight(w1)
    w_packed1 = sm103.pack_hc_weight_sm103(parts1[0], parts1[1])
    _, _, comb1 = hc_mix_stats_sinkhorn_bf16x3(
        x, parts1, scale, base, 20, EPS, EPS, decode_grid=True, sm103_packed=w_packed1
    )

    parts2 = split_bf16_hc_weight(w2)
    w_packed2 = sm103.pack_hc_weight_sm103(parts2[0], parts2[1])
    pre2, post2, comb2 = hc_mix_stats_sinkhorn_bf16x3(
        x, parts2, scale, base, 20, EPS, EPS, decode_grid=True, sm103_packed=w_packed2
    )
    assert not torch.allclose(comb1, comb2)

    # CUDA Graph capture & replay.
    g = torch.cuda.CUDAGraph()
    with (
        patch.object(
            sm103,
            "hc_mix_stats_sinkhorn_sm103",
            wraps=sm103.hc_mix_stats_sinkhorn_sm103,
        ) as spy,
        torch.cuda.graph(g),
    ):
        g_pre, g_post, g_comb = hc_mix_stats_sinkhorn_bf16x3(
            x,
            parts2,
            scale,
            base,
            20,
            EPS,
            EPS,
            decode_grid=True,
            sm103_packed=w_packed2,
        )
    spy.assert_called_once()
    g.replay()
    torch.testing.assert_close(g_pre, pre2, rtol=0, atol=0)
    torch.testing.assert_close(g_post, post2, rtol=0, atol=0)
    torch.testing.assert_close(g_comb, comb2, rtol=0, atol=0)


def test_hc_mix_sinkhorn_sm103_direct_packed_fallback():
    from sglang.kernels.ops.layernorm import mhc_mix_sinkhorn_sm103 as sm103
    from sglang.kernels.ops.layernorm.mhc import split_bf16_hc_weight

    x, w, scale, base = _hc_mix_inputs(960, large_logits=False, seed=77)
    parts = split_bf16_hc_weight(w)
    w_packed = sm103.pack_hc_weight_sm103(parts[0], parts[1])
    pre, post, comb = sm103.hc_mix_stats_sinkhorn_sm103(
        x, w_packed, scale, base, EPS, EPS
    )
    pre_ref, post_ref, comb_ref = _hc_mix_fp32_ref(x, w, scale, base)
    torch.testing.assert_close(pre, pre_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(post, post_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(comb, comb_ref, rtol=1e-4, atol=1e-4)


def test_hc_mix_sinkhorn_sm103_unaligned_weight_and_model_dispatch():
    from unittest.mock import patch

    from sglang.kernels.ops.layernorm import mhc_mix_sinkhorn_sm103 as sm103
    from sglang.kernels.ops.layernorm.mhc import split_bf16_hc_weight
    from sglang.srt.models import deepseek_v4_mhc as model_mhc

    x, w, scale, base = _hc_mix_inputs(2048, large_logits=False, seed=91)
    parts = split_bf16_hc_weight(w)
    w_packed = sm103.pack_hc_weight_sm103(parts[0], parts[1])

    # Unaligned contiguous weight view (offset by 1 bf16 element = 2 bytes) falls back cleanly.
    raw = torch.empty(parts[0].numel() + 1, dtype=torch.bfloat16, device="cuda")
    w0_unaligned = raw[1:].view_as(parts[0]).copy_(parts[0])
    assert w0_unaligned.is_contiguous() and w0_unaligned.data_ptr() % 16 != 0
    with patch.object(
        sm103, "_hc_mix_stats_sinkhorn_sm103_umma", side_effect=AssertionError("umma")
    ):
        pre_u, post_u, comb_u = sm103.hc_mix_stats_sinkhorn_sm103(
            x[:256],
            w_packed,
            scale,
            base,
            EPS,
            EPS,
            weight_parts=(w0_unaligned, parts[1], parts[2]),
        )
    pre_ref, post_ref, comb_ref = _hc_mix_fp32_ref(x[:256], w, scale, base)
    torch.testing.assert_close(pre_u, pre_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(post_u, post_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(comb_u, comb_ref, rtol=1e-4, atol=1e-4)

    # For M >= 257, unaligned weight_parts must route to the 3-part Triton fallback
    # (not the 2-part packed TMA kernel) so weight_parts[2] precision is preserved.
    a = 0.25 + 2.0**-11
    w_alt = torch.empty((24, 20480), dtype=torch.float32, device="cuda")
    w_alt[:, 0::2] = a + 2.0**-21
    w_alt[:, 1::2] = -a
    alt_parts = split_bf16_hc_weight(w_alt)
    alt_packed = sm103.pack_hc_weight_sm103(alt_parts[0], alt_parts[1])
    raw_alt = torch.empty(alt_parts[0].numel() + 1, dtype=torch.bfloat16, device="cuda")
    alt0_unaligned = raw_alt[1:].view_as(alt_parts[0]).copy_(alt_parts[0])
    assert alt0_unaligned.is_contiguous() and alt0_unaligned.data_ptr() % 16 != 0
    x_alt = torch.ones((257, 20480), dtype=torch.bfloat16, device="cuda")
    scale_one = torch.ones((3,), dtype=torch.float32, device="cuda")
    base_zero = torch.zeros((24,), dtype=torch.float32, device="cuda")
    with (
        patch.object(
            sm103,
            "_hc_mix_stats_sinkhorn_sm103_umma",
            side_effect=AssertionError("umma"),
        ),
        patch.object(
            sm103,
            "_hc_mix_stats_sinkhorn_sm103",
            side_effect=AssertionError("packed"),
        ),
    ):
        pre_alt, post_alt, comb_alt = sm103.hc_mix_stats_sinkhorn_sm103(
            x_alt,
            alt_packed,
            scale_one,
            base_zero,
            EPS,
            EPS,
            weight_parts=(alt0_unaligned, alt_parts[1], alt_parts[2]),
        )
    pre_alt_ref, post_alt_ref, comb_alt_ref = _hc_mix_fp32_ref(
        x_alt, w_alt, scale_one, base_zero
    )
    torch.testing.assert_close(pre_alt, pre_alt_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(post_alt, post_alt_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(comb_alt, comb_alt_ref, rtol=1e-4, atol=1e-4)

    # Model-level dispatch hits UMMA at M=2048 and exits SM103 fast path at M=2049.
    cfg = model_mhc.HcConfig(
        mult=4,
        sinkhorn_iters=20,
        eps=EPS,
        rms_eps=EPS,
        hidden=5120,
        pre_from_prev=False,
        cp_prefill=False,
    )
    hc = model_mhc.HcSubLayer(
        cfg=cfg,
        fn=w,
        scale=scale,
        base=base,
        norm=None,
        tf32_parts=None,
        bf16_parts=parts,
        sm103_packed=w_packed,
    )
    with patch.object(
        sm103,
        "_hc_mix_stats_sinkhorn_sm103_umma",
        wraps=sm103._hc_mix_stats_sinkhorn_sm103_umma,
    ) as spy_umma:
        actual = model_mhc.mix_stats(hc, x.view(2048, 4, 5120))
    spy_umma.assert_called_once()
    pre_2048, post_2048, comb_2048 = _hc_mix_fp32_ref(x, w, scale, base)
    torch.testing.assert_close(actual[0], pre_2048, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(actual[1], post_2048, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(actual[2], comb_2048, rtol=1e-4, atol=1e-4)

    x_2049, _, _, _ = _hc_mix_inputs(2049, large_logits=False, seed=92)
    with patch.object(
        sm103, "_hc_mix_stats_sinkhorn_sm103_umma", side_effect=AssertionError("umma")
    ):
        model_mhc.mix_stats(hc, x_2049.view(2049, 4, 5120))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
