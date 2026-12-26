"""Single-kernel Triton ops for beam search partition scan and device traceback."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _joint_select_partition_kernel(
    cand_scores_ptr,
    parent_ptr,
    tokens_ptr,
    stop_ids_ptr,
    next_tokens_ptr,
    out_parent_ptr,
    new_cum_logprobs_ptr,
    num_survivors_ptr,
    fin_tokens_ptr,
    fin_parent_ptr,
    fin_cum_logprobs_ptr,
    num_finished_ptr,
    num_candidates,
    num_stop,
    beam_width,
    BLOCK_C: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    c_offs = tl.arange(0, BLOCK_C)
    c_mask = c_offs < num_candidates
    tokens = tl.load(tokens_ptr + c_offs, mask=c_mask, other=0)
    parents = tl.load(parent_ptr + c_offs, mask=c_mask, other=0)
    scores = tl.load(cand_scores_ptr + c_offs, mask=c_mask, other=0.0)

    is_stop = tl.zeros((BLOCK_C,), dtype=tl.int32)
    for start in range(0, num_stop, BLOCK_S):
        s_offs = start + tl.arange(0, BLOCK_S)
        s_mask = s_offs < num_stop
        stop_vals = tl.load(stop_ids_ptr + s_offs, mask=s_mask, other=0)
        eq = (tokens[:, None] == stop_vals[None, :]) & s_mask[None, :]
        is_stop = is_stop | tl.max(eq.to(tl.int32), axis=1)

    is_stop_b = (is_stop != 0) & c_mask
    non_stop_i = (c_mask & ~is_stop_b).to(tl.int32)
    non_stop_rank = tl.cumsum(non_stop_i, axis=0)
    survivor = (non_stop_i != 0) & (non_stop_rank <= beam_width)
    examined = (non_stop_rank - non_stop_i) < beam_width
    finished = is_stop_b & examined
    fin_rank = tl.cumsum(finished.to(tl.int32), axis=0)

    # Zero outputs first? No: only [0, num_survivors) / [0, num_finished) are valid
    # per SelectResult contract, and writing zeros for unused slots keeps exact parity
    # with _scatter_fixed dumps.
    k_offs = tl.arange(0, BLOCK_C)
    tl.store(next_tokens_ptr + k_offs, 0, mask=k_offs < beam_width)
    tl.store(out_parent_ptr + k_offs, 0, mask=k_offs < beam_width)
    tl.store(new_cum_logprobs_ptr + k_offs, 0.0, mask=k_offs < beam_width)
    tl.store(fin_tokens_ptr + c_offs, 0, mask=c_mask)
    tl.store(fin_parent_ptr + c_offs, 0, mask=c_mask)
    tl.store(fin_cum_logprobs_ptr + c_offs, 0.0, mask=c_mask)

    tl.debug_barrier()

    surv_dst = non_stop_rank - 1
    tl.store(next_tokens_ptr + surv_dst, tokens, mask=survivor)
    tl.store(out_parent_ptr + surv_dst, parents, mask=survivor)
    tl.store(new_cum_logprobs_ptr + surv_dst, scores, mask=survivor)

    fin_dst = fin_rank - 1
    tl.store(fin_tokens_ptr + fin_dst, tokens, mask=finished)
    tl.store(fin_parent_ptr + fin_dst, parents, mask=finished)
    tl.store(fin_cum_logprobs_ptr + fin_dst, scores, mask=finished)

    tl.store(num_survivors_ptr, tl.sum(survivor.to(tl.int64), axis=0))
    tl.store(num_finished_ptr, tl.sum(finished.to(tl.int64), axis=0))


def joint_select_partition_triton(
    cand_scores: torch.Tensor,
    parent: torch.Tensor,
    tokens: torch.Tensor,
    stop_token_ids: torch.Tensor,
    beam_width: int,
):
    """Single-block fused exclusive-scan partition for beam search joint_select."""
    num_candidates = tokens.numel()
    device = tokens.device
    next_tokens = torch.empty(beam_width, dtype=tokens.dtype, device=device)
    out_parent = torch.empty(beam_width, dtype=parent.dtype, device=device)
    new_cum_logprobs = torch.empty(beam_width, dtype=cand_scores.dtype, device=device)
    num_survivors = torch.empty((), dtype=torch.int64, device=device)
    fin_tokens = torch.empty(num_candidates, dtype=tokens.dtype, device=device)
    fin_parent = torch.empty(num_candidates, dtype=parent.dtype, device=device)
    fin_cum_logprobs = torch.empty(
        num_candidates, dtype=cand_scores.dtype, device=device
    )
    num_finished = torch.empty((), dtype=torch.int64, device=device)

    block_c = max(16, triton.next_power_of_2(num_candidates))
    num_stop = stop_token_ids.numel()
    block_s = min(64, max(16, triton.next_power_of_2(max(num_stop, 1))))
    _joint_select_partition_kernel[(1,)](
        cand_scores,
        parent,
        tokens,
        stop_token_ids,
        next_tokens,
        out_parent,
        new_cum_logprobs,
        num_survivors,
        fin_tokens,
        fin_parent,
        fin_cum_logprobs,
        num_finished,
        num_candidates,
        num_stop,
        beam_width,
        BLOCK_C=block_c,
        BLOCK_S=block_s,
        num_warps=1 if block_c <= 64 else 4,
    )
    return (
        next_tokens,
        out_parent,
        new_cum_logprobs,
        num_survivors,
        fin_tokens,
        fin_parent,
        fin_cum_logprobs,
        num_finished,
    )


@triton.jit
def _beam_traceback_kernel(
    hist_tokens_ptr,
    hist_parents_ptr,
    final_tokens_ptr,
    final_parents_ptr,
    out_ptr,
    num_hist_steps,
    hist_tok_row_stride,
    hist_tok_col_stride,
    hist_par_row_stride,
    hist_par_col_stride,
    final_tok_stride,
    final_par_stride,
    out_stride,
):
    beam = tl.program_id(0).to(tl.int64)
    last_tok = tl.load(final_tokens_ptr + beam * final_tok_stride)
    parent = tl.load(final_parents_ptr + beam * final_par_stride).to(tl.int64)
    tl.store(out_ptr + beam * out_stride + num_hist_steps, last_tok)
    for idx in range(num_hist_steps):
        step = num_hist_steps - 1 - idx
        tok = tl.load(
            hist_tokens_ptr + step * hist_tok_row_stride + parent * hist_tok_col_stride
        )
        parent = tl.load(
            hist_parents_ptr + step * hist_par_row_stride + parent * hist_par_col_stride
        ).to(tl.int64)
        tl.store(out_ptr + beam * out_stride + step, tok)


def beam_traceback_triton(
    hist_tokens: torch.Tensor,
    hist_parents: torch.Tensor,
    final_tokens: torch.Tensor,
    final_parents: torch.Tensor,
) -> torch.Tensor:
    """Walk beam parent pointers backwards on device in a single kernel launch."""
    num_hist_steps = hist_tokens.shape[0]
    beam_width = final_tokens.shape[0]
    out = torch.empty(
        (beam_width, num_hist_steps + 1),
        dtype=final_tokens.dtype,
        device=final_tokens.device,
    )
    _beam_traceback_kernel[(beam_width,)](
        hist_tokens,
        hist_parents,
        final_tokens,
        final_parents,
        out,
        num_hist_steps,
        hist_tokens.stride(0),
        hist_tokens.stride(1),
        hist_parents.stride(0),
        hist_parents.stride(1),
        final_tokens.stride(0),
        final_parents.stride(0),
        out.stride(0),
        num_warps=1,
    )
    return out
