"""Grouped RMSNorm Triton kernels."""

import torch
import triton
import triton.language as tl


@triton.jit
def _grouped_rmsnorm3_direct_kernel(
    x_ptr,
    w0_ptr,
    w1_ptr,
    w2_ptr,
    out_ptr,
    x_row_stride,
    out_row_stride,
    group_dim,
    eps,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1)
    w_ptr = tl.where(g == 0, w0_ptr, tl.where(g == 1, w1_ptr, w2_ptr))
    base_off = g.to(tl.int64) * group_dim
    sum_sq = tl.zeros((BLOCK,), dtype=tl.float32)
    for col_start in range(0, group_dim, BLOCK):
        cols = col_start + tl.arange(0, BLOCK)
        mask = cols < group_dim
        x = tl.load(
            x_ptr + row * x_row_stride + base_off + cols, mask=mask, other=0.0
        ).to(tl.float32)
        sum_sq += x * x
    inv_rms = tl.rsqrt(tl.sum(sum_sq, axis=0) / group_dim + eps)
    for col_start in range(0, group_dim, BLOCK):
        cols = col_start + tl.arange(0, BLOCK)
        mask = cols < group_dim
        x = tl.load(
            x_ptr + row * x_row_stride + base_off + cols, mask=mask, other=0.0
        ).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        y = (x * inv_rms * w).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + row * out_row_stride + base_off + cols, y, mask=mask)


def grouped_rmsnorm3_direct(
    hidden_states: torch.Tensor,
    w0: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Normalize 3 contiguous feature chunks directly into one output buffer.

    Eliminates per-chunk RMSNorm intermediates and the trailing ``torch.cat``.
    """
    if hidden_states.ndim != 2:
        raise ValueError(
            f"hidden_states must be 2D, got shape {tuple(hidden_states.shape)}"
        )
    if hidden_states.stride(1) != 1:
        raise ValueError(
            f"hidden_states must have unit inner stride, got {hidden_states.stride()}"
        )
    for idx, w in enumerate((w0, w1, w2)):
        if w.ndim != 1 or w.stride(0) != 1:
            raise ValueError(
                f"w{idx} must be 1D contiguous, got shape={tuple(w.shape)}, stride={w.stride()}"
            )
    group_dim = w0.numel()
    if group_dim == 0:
        raise ValueError("weight length must be positive")
    if w1.numel() != group_dim or w2.numel() != group_dim:
        raise ValueError(
            f"weights must share length, got ({group_dim}, {w1.numel()}, {w2.numel()})"
        )
    m, total_dim = hidden_states.shape
    if total_dim != 3 * group_dim:
        raise ValueError(
            f"hidden_states width ({total_dim}) must equal 3 * weight length ({3 * group_dim})"
        )
    out = torch.empty(
        (m, total_dim), dtype=hidden_states.dtype, device=hidden_states.device
    )
    if m == 0:
        return out
    block = min(triton.next_power_of_2(group_dim), 4096)
    _grouped_rmsnorm3_direct_kernel[(m, 3)](
        hidden_states,
        w0,
        w1,
        w2,
        out,
        hidden_states.stride(0),
        out.stride(0),
        group_dim,
        eps,
        BLOCK=block,
        num_warps=4 if block <= 1024 else 8,
    )
    return out
