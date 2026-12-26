from __future__ import annotations

from typing import Optional

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False

PREFIX_MLP_MIN_BATCH = 2
PREFIX_MLP_MAX_BATCH = 128
PREFIX_MLP_MIN_TOKENS = 256
PREFIX_MLP_DEDUP_RATIO = 0.85

if _HAS_TRITON:

    @triton.jit
    def _prefix_mlp_lcp_kernel(
        input_ids_ptr,
        positions_ptr,
        starts_ptr,
        lens_ptr,
        lcp_ptr,
        B: int,
        BLOCK: tl.constexpr,
    ):
        a = tl.program_id(0)
        b = tl.program_id(1)
        if a >= b:
            return
        start_a = tl.load(starts_ptr + a)
        start_b = tl.load(starts_ptr + b)
        len_a = tl.load(lens_ptr + a)
        len_b = tl.load(lens_ptr + b)
        limit = tl.minimum(len_a, len_b)
        result = limit
        done = 0
        k = 0
        while (k < limit) & (done == 0):
            offs = k + tl.arange(0, BLOCK)
            mask = offs < limit
            ta = tl.load(input_ids_ptr + start_a + offs, mask=mask, other=-1)
            tb = tl.load(input_ids_ptr + start_b + offs, mask=mask, other=-2)
            pa = tl.load(positions_ptr + start_a + offs, mask=mask, other=-1)
            pb = tl.load(positions_ptr + start_b + offs, mask=mask, other=-2)
            mismatch = mask & ((ta != tb) | (pa != pb))
            has_mm = tl.sum(mismatch.to(tl.int32), axis=0) > 0
            if has_mm:
                result = tl.min(tl.where(mismatch, offs, limit), axis=0)
                done = 1
            k += BLOCK
        tl.store(lcp_ptr + b * B + a, result)

    @triton.jit
    def _prefix_mlp_assign_reps_kernel(
        starts_ptr,
        lens_ptr,
        lcp_ptr,
        is_unique_ptr,
        rep_tok_ptr,
        B: int,
        BLOCK: tl.constexpr,
    ):
        b = tl.program_id(0)
        tile = tl.program_id(1)
        start_b = tl.load(starts_ptr + b)
        len_b = tl.load(lens_ptr + b)
        k = tile * BLOCK + tl.arange(0, BLOCK)
        mask = k < len_b
        best_a = tl.full((BLOCK,), b, dtype=tl.int32)
        for a in range(b):
            lcp_ba = tl.load(lcp_ptr + b * B + a)
            match = (k < lcp_ba) & (best_a == b)
            best_a = tl.where(match, a, best_a)
        is_uniq = (best_a == b).to(tl.int32)
        rep_start = tl.load(starts_ptr + best_a, mask=mask, other=0)
        tl.store(is_unique_ptr + start_b + k, is_uniq, mask=mask)
        tl.store(rep_tok_ptr + start_b + k, (rep_start + k).to(tl.int64), mask=mask)


def build_prefix_mlp_plan(
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    extend_seq_lens_cpu: list[int],
    extend_start_loc: Optional[torch.Tensor] = None,
    extend_seq_lens: Optional[torch.Tensor] = None,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Build exact ``(unique_indices, inverse_indices)`` for shared causal prefixes.

    Coverage: CUDA tensors with ``2 <= batch_size <= 128``, ``num_tokens >= 256``,
    every sequence length strictly positive, and ``sum(extend_seq_lens_cpu) ==
    num_tokens``. Returns ``None`` when Triton is unavailable, inputs do not meet
    those checks, or fewer than 15% of tokens can be deduplicated.
    """
    if not _HAS_TRITON or not input_ids.is_cuda or not positions.is_cuda:
        return None
    bs = len(extend_seq_lens_cpu)
    if bs < PREFIX_MLP_MIN_BATCH or bs > PREFIX_MLP_MAX_BATCH:
        return None
    num_tokens = int(input_ids.shape[0])
    if num_tokens < PREFIX_MLP_MIN_TOKENS or int(positions.shape[0]) != num_tokens:
        return None
    if any(length <= 0 for length in extend_seq_lens_cpu):
        return None
    if sum(extend_seq_lens_cpu) != num_tokens:
        return None
    max_len = max(extend_seq_lens_cpu)

    device = input_ids.device
    ids = input_ids if input_ids.is_contiguous() else input_ids.contiguous()
    pos = positions if positions.is_contiguous() else positions.contiguous()
    if (
        extend_seq_lens is not None
        and extend_seq_lens.shape[0] == bs
        and extend_seq_lens.device == device
    ):
        lens = extend_seq_lens.to(dtype=torch.int32).contiguous()
    else:
        lens = torch.tensor(extend_seq_lens_cpu, dtype=torch.int32, device=device)
    if extend_start_loc is not None and extend_start_loc.shape[0] == bs:
        starts = extend_start_loc.to(dtype=torch.int32, device=device).contiguous()
    else:
        starts = torch.zeros(bs, dtype=torch.int32, device=device)
        starts[1:] = torch.cumsum(lens[:-1], dim=0, dtype=torch.int32)

    # Zero tokens can share a causal prefix if all sequences start with distinct tokens.
    if torch.unique(ids.index_select(0, starts)).numel() == bs:
        return None

    lcp = torch.zeros((bs, bs), dtype=torch.int32, device=device)
    _prefix_mlp_lcp_kernel[(bs, bs)](
        ids,
        pos,
        starts,
        lens,
        lcp,
        B=bs,
        BLOCK=256,
    )
    is_unique = torch.empty(num_tokens, dtype=torch.int32, device=device)
    rep_tok = torch.empty(num_tokens, dtype=torch.int64, device=device)
    block = 256
    _prefix_mlp_assign_reps_kernel[(bs, triton.cdiv(max_len, block))](
        starts,
        lens,
        lcp,
        is_unique,
        rep_tok,
        B=bs,
        BLOCK=block,
    )
    prefix_sum = torch.cumsum(is_unique, dim=0, dtype=torch.int64)
    num_unique = int(prefix_sum[-1].item())
    if num_unique <= 0 or num_unique >= int(PREFIX_MLP_DEDUP_RATIO * num_tokens):
        return None
    unique_idx = torch.nonzero(is_unique, as_tuple=False).squeeze(1)
    compact_id = prefix_sum - 1
    inv_idx = compact_id.index_select(0, rep_tok)
    return unique_idx, inv_idx
