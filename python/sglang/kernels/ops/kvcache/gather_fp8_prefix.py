"""Pack a single KV head per rank from physical FP8 slots for dense attention."""

import torch
import triton
import triton.language as tl


@triton.jit
def _gather_prefix(K, V, Slots, Kout, Vout, N, Ks, Vs, ROWS: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    valid = row < N
    src = tl.load(Slots + row, valid, 0).to(tl.int64)
    col = tl.arange(0, 128)
    read = src[:, None] * 128 + col[None, :]
    write = row[:, None] * 128 + col[None, :]
    k = tl.load(K + read, valid[:, None], 0.0).to(tl.float32)
    v = tl.load(V + read, valid[:, None], 0.0).to(tl.float32)
    tl.store(Kout + write, k * Ks, valid[:, None])
    tl.store(Vout + write, v * Vs, valid[:, None])


def gather_fp8_prefix(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slots: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> None:
    """Gather contiguous [slots, 1, 128] E4M3 KV into two BF16 buffers on CUDA.

    Slots are packed token IDs in logical prefix order. Each output must hold
    at least len(slots) rows. Only the referenced rows are converted.
    """
    n = slots.numel()
    if not n:
        return
    _gather_prefix[(triton.cdiv(n, 16),)](
        k_cache, v_cache, slots, k_out, v_out, n, k_scale, v_scale, ROWS=16
    )
