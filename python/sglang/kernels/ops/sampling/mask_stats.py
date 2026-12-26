"""Single-pass Triton reduction for sampling-mask support mass and length."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _mask_support_stats_kernel(
    weights_ptr,
    support_mass_ptr,
    realized_lengths_ptr,
    vocab_size,
    row_stride,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    row_base = weights_ptr + row * row_stride
    mass = tl.zeros((), dtype=tl.float32)
    count = tl.zeros((), dtype=tl.int32)
    for start in range(0, vocab_size, BLOCK_V):
        offs = start + tl.arange(0, BLOCK_V)
        mask = offs < vocab_size
        w = tl.load(row_base + offs, mask=mask, other=0.0).to(tl.float32)
        pos = mask & (w > 0.0)
        mass += tl.sum(tl.where(pos, w, 0.0), axis=0)
        count += tl.sum(pos.to(tl.int32), axis=0)
    tl.store(support_mass_ptr + row, mass)
    tl.store(realized_lengths_ptr + row, count)


def mask_support_stats(weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-row (support_mass float32, realized_lengths int32) in one read."""
    if not weights.is_cuda or weights.ndim != 2 or weights.stride(1) != 1:
        raise ValueError(
            "weights must be a 2D CUDA tensor with contiguous last dim, "
            f"got shape={tuple(weights.shape)} stride={weights.stride()}"
        )
    rows, vocab_size = weights.shape
    device = weights.device
    support_mass = torch.empty((rows,), dtype=torch.float32, device=device)
    realized_lengths = torch.empty((rows,), dtype=torch.int32, device=device)
    if rows == 0:
        return support_mass, realized_lengths
    block_v = 2048
    _mask_support_stats_kernel[(rows,)](
        weights,
        support_mass,
        realized_lengths,
        vocab_size,
        weights.stride(0),
        BLOCK_V=block_v,
        num_warps=8,
    )
    return support_mass, realized_lengths
