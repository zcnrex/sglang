"""Fused CUDA Triton kernels for in-place sampling penalties (frequency/presence/repetition/min_new_tokens)."""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _apply_min_new_tokens_penalty_kernel(
    logits_ptr,
    rows_ptr,
    penalty_indices_ptr,
    lens_ptr,
    min_new_tokens_ptr,
    stop_token_ids_ptr,
    vocab_size,
    logits_row_stride,
    stop_row_stride,
    stop_width,
    BLOCK_K: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64)
    pidx = tl.load(penalty_indices_ptr + i).to(tl.int64)
    cur_len = tl.load(lens_ptr + pidx)
    min_len = tl.load(min_new_tokens_ptr + pidx)
    if cur_len >= min_len:
        return
    row = tl.load(rows_ptr + i).to(tl.int64)
    row_base = logits_ptr + row * logits_row_stride
    stop_base = stop_token_ids_ptr + pidx * stop_row_stride
    for start in range(0, stop_width, BLOCK_K):
        k_offs = start + tl.arange(0, BLOCK_K)
        k_mask = k_offs < stop_width
        tid = tl.load(stop_base + k_offs, mask=k_mask, other=vocab_size).to(tl.int64)
        valid = k_mask & (tid >= 0) & (tid < vocab_size)
        tl.store(row_base + tid, -float("inf"), mask=valid)


@triton.jit
def _apply_fused_penalties_kernel(
    logits_ptr,
    rows_ptr,
    penalty_indices_ptr,
    counts_ptr,
    freq_ptr,
    pres_ptr,
    rep_ptr,
    vocab_size,
    logits_row_stride,
    counts_row_stride,
    HAS_FREQ: tl.constexpr,
    HAS_PRES: tl.constexpr,
    HAS_REP: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64)
    block_id = tl.program_id(1).to(tl.int64)
    v_offs = block_id * BLOCK_V + tl.arange(0, BLOCK_V)
    mask = v_offs < vocab_size

    row = tl.load(rows_ptr + i).to(tl.int64)
    pidx = tl.load(penalty_indices_ptr + i).to(tl.int64)

    c = tl.load(counts_ptr + pidx * counts_row_stride + v_offs, mask=mask, other=0)
    logits_ptrs = logits_ptr + row * logits_row_stride + v_offs
    x_orig = tl.load(logits_ptrs, mask=mask, other=0.0)
    x = x_orig.to(tl.float32)

    if HAS_FREQ or HAS_PRES:
        additive = tl.zeros((BLOCK_V,), dtype=tl.float32)
        if HAS_FREQ:
            f = tl.load(freq_ptr + pidx).to(tl.float32)
            additive = additive - c.to(tl.float32) * f
        if HAS_PRES:
            p = tl.load(pres_ptr + pidx).to(tl.float32)
            present_f = (c > 0).to(tl.float32)
            additive = additive - present_f * p
        # Preserve intermediate rounding in logits.dtype before repetition's
        # zero-crossing branch (matches logits.add_(additive) then where).
        x = (x + additive).to(x_orig.dtype).to(tl.float32)

    if HAS_REP:
        r = tl.load(rep_ptr + pidx).to(tl.float32)
        present = c > 0
        scaled = tl.where(x < 0.0, x * r, x / r)
        x = tl.where(present, scaled, x)

    tl.store(logits_ptrs, x.to(x_orig.dtype), mask=mask)


def _validate_rows_and_logits(
    logits: torch.Tensor,
    rows: torch.Tensor,
    penalty_indices: torch.Tensor,
) -> int:
    if not logits.is_cuda or logits.ndim != 2 or logits.stride(1) != 1:
        raise ValueError(
            "logits must be a 2D CUDA tensor with contiguous last dim, "
            f"got shape={tuple(logits.shape)} stride={logits.stride()}"
        )
    if (
        rows.ndim != 1
        or rows.stride(0) != 1
        or penalty_indices.ndim != 1
        or penalty_indices.stride(0) != 1
    ):
        raise ValueError("rows and penalty_indices must be contiguous 1D tensors")
    num_penalized = rows.numel()
    if num_penalized != penalty_indices.numel():
        raise ValueError(
            f"rows ({num_penalized}) and penalty_indices ({penalty_indices.numel()}) must have equal length"
        )
    return num_penalized


def apply_min_new_tokens_penalty(
    logits: torch.Tensor,
    rows: torch.Tensor,
    penalty_indices: torch.Tensor,
    lens: torch.Tensor,
    min_new_tokens: torch.Tensor,
    stop_token_ids: torch.Tensor,
) -> None:
    """Scatter -inf into valid stop tokens for penalized rows with len < min_new_tokens."""
    num_penalized = _validate_rows_and_logits(logits, rows, penalty_indices)
    if lens.ndim != 1 or lens.stride(0) != 1:
        raise ValueError("lens must be a contiguous 1D tensor")
    if min_new_tokens.ndim != 1 or min_new_tokens.stride(0) != 1:
        raise ValueError("min_new_tokens must be a contiguous 1D tensor")
    if stop_token_ids.ndim != 2 or stop_token_ids.stride(1) != 1:
        raise ValueError("stop_token_ids must be a 2D tensor with contiguous last dim")
    if not (lens.shape[0] == min_new_tokens.shape[0] == stop_token_ids.shape[0]):
        raise ValueError("lens, min_new_tokens, and stop_token_ids must share dim 0")
    if num_penalized == 0:
        return
    vocab_size = logits.shape[1]
    stop_width = stop_token_ids.shape[1]
    if stop_width == 0:
        return
    block_k = min(1024, max(32, triton.next_power_of_2(stop_width)))
    _apply_min_new_tokens_penalty_kernel[(num_penalized,)](
        logits,
        rows,
        penalty_indices,
        lens,
        min_new_tokens,
        stop_token_ids,
        vocab_size,
        logits.stride(0),
        stop_token_ids.stride(0),
        stop_width,
        BLOCK_K=block_k,
        num_warps=4,
    )


def apply_fused_penalties(
    logits: torch.Tensor,
    rows: torch.Tensor,
    penalty_indices: torch.Tensor,
    counts: torch.Tensor,
    lens: Optional[torch.Tensor],
    frequency: Optional[torch.Tensor],
    presence: Optional[torch.Tensor],
    repetition: Optional[torch.Tensor],
    min_new_tokens: Optional[torch.Tensor],
    stop_token_ids: Optional[torch.Tensor],
) -> None:
    """Apply frequency, presence, repetition, and min_new_tokens penalties in place."""
    num_penalized = _validate_rows_and_logits(logits, rows, penalty_indices)
    if counts.ndim != 2 or counts.stride(1) != 1:
        raise ValueError("counts must be a 2D tensor with contiguous last dim")
    if counts.shape[1] != logits.shape[1]:
        raise ValueError(
            f"counts vocab dim ({counts.shape[1]}) must match logits vocab dim ({logits.shape[1]})"
        )
    for name, param in (
        ("frequency", frequency),
        ("presence", presence),
        ("repetition", repetition),
    ):
        if param is not None and (
            param.ndim != 1 or param.stride(0) != 1 or param.shape[0] != counts.shape[0]
        ):
            raise ValueError(
                f"{name} must be a contiguous 1D tensor matching counts dim 0"
            )
    if num_penalized == 0:
        return
    vocab_size = logits.shape[1]
    if frequency is not None or presence is not None or repetition is not None:
        block_v = 1024
        grid = (num_penalized, triton.cdiv(vocab_size, block_v))
        _apply_fused_penalties_kernel[grid](
            logits,
            rows,
            penalty_indices,
            counts,
            frequency if frequency is not None else counts,
            presence if presence is not None else counts,
            repetition if repetition is not None else counts,
            vocab_size,
            logits.stride(0),
            counts.stride(0),
            HAS_FREQ=frequency is not None,
            HAS_PRES=presence is not None,
            HAS_REP=repetition is not None,
            BLOCK_V=block_v,
            num_warps=4,
        )
    if min_new_tokens is not None and stop_token_ids is not None and lens is not None:
        apply_min_new_tokens_penalty(
            logits, rows, penalty_indices, lens, min_new_tokens, stop_token_ids
        )
