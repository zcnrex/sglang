"""Blackwell (SM100/SM103) uniform-batch paged MQA decode Triton kernel for QSA."""

from __future__ import annotations

import math
from typing import Optional

import torch
import triton
import triton.language as tl

_DECODE_UNIFORM_BLOCK_N = 64


def _scoring_dtype(q: torch.Tensor, k: torch.Tensor) -> torch.dtype:
    if q.dtype == torch.float8_e4m3fn or k.dtype == torch.float8_e4m3fn:
        if q.dtype != k.dtype:
            raise ValueError(
                "QSA fp8 scoring needs Q and the compressed K in the same dtype, "
                f"got q={q.dtype} k={k.dtype}"
            )
        return torch.float8_e4m3fn
    return torch.bfloat16


def _validate_decode_inputs(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
) -> None:
    if q.ndim != 3 or q.shape[1] <= 0 or q.shape[2] <= 0:
        raise ValueError(f"QSA requires q [tokens, heads, head_dim], got {q.shape}")
    if k_cache.ndim != 4 or k_cache.shape[2] != 1:
        raise ValueError(
            "QSA decode cache must be [pages, page_size, 1, head_dim], "
            f"got {tuple(k_cache.shape)}"
        )
    if k_cache.shape[-1] != q.shape[-1]:
        raise ValueError("QSA query and key head dimensions must match")
    if page_table.ndim != 2 or page_table.shape[0] != q.shape[0]:
        raise ValueError("QSA decode page table must have one row per query")
    if context_lens.numel() != q.shape[0]:
        raise ValueError("QSA decode context lengths must have one entry per query")


def _uniform_decode_grid_n(
    num_requests: int, columns: int, device: torch.device
) -> int:
    num_tiles = triton.cdiv(columns, _DECODE_UNIFORM_BLOCK_N)
    if num_tiles <= 1:
        return 1
    num_sms = (
        torch.cuda.get_device_properties(device).multi_processor_count
        if device.type == "cuda"
        else 128
    )
    max_n_programs = max(1, triton.cdiv(num_sms * 4, max(num_requests, 1)))
    return min(num_tiles, max_n_programs)


@triton.jit
def _qsa_mqa_paged_uniform_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    context_lens_ptr,
    logits_ptr,
    inv_scale,
    stride_q_row,
    stride_q_head,
    stride_cache_page,
    stride_cache_tok,
    stride_table_row,
    stride_logits_row,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    MAX_MODEL_LEN: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    NUM_HEADS_PADDED: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    DECODE_QUERY_LEN: tl.constexpr,
    N_DOT: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MIN_SCORED_LEN: tl.constexpr,
    STAGES: tl.constexpr,
) -> None:
    """Share compressed K-cache loads across all verify rows of each request."""
    request = tl.program_id(0)
    prog_n = tl.program_id(1)
    num_progs_n = tl.num_programs(1)
    N_ROWS: tl.constexpr = N_DOT // NUM_HEADS_PADDED
    query_offsets = tl.arange(0, N_ROWS)
    valid_query_offsets = query_offsets < DECODE_QUERY_LEN
    rows = request * DECODE_QUERY_LEN + query_offsets
    visible = tl.load(context_lens_ptr + rows, mask=valid_query_offsets, other=0)
    max_visible = tl.max(visible, axis=0)
    if max_visible <= MIN_SCORED_LEN:
        return

    num_columns = tl.minimum(PAGE_TABLE_WIDTH * PAGE_SIZE, MAX_MODEL_LEN)
    num_visible_tiles = tl.cdiv(tl.minimum(max_visible, num_columns), BLOCK_N)
    if prog_n >= num_visible_tiles:
        return

    dims = tl.arange(0, BLOCK_D)
    n = tl.arange(0, N_DOT)
    query_offset = n // NUM_HEADS_PADDED
    head = n % NUM_HEADS_PADDED
    valid_query = (query_offset < DECODE_QUERY_LEN) & (head < NUM_HEADS)
    q_rows = (request * DECODE_QUERY_LEN + query_offset).to(tl.int64)
    query = tl.load(
        q_ptr
        + q_rows[None, :] * stride_q_row
        + head[None, :] * stride_q_head
        + dims[:, None],
        mask=valid_query[None, :] & (dims[:, None] < HEAD_DIM),
        other=0.0,
    )
    table_row = (request * DECODE_QUERY_LEN + (DECODE_QUERY_LEN - 1)).to(tl.int64)
    column_offsets = tl.arange(0, BLOCK_N)
    for tile in tl.range(prog_n, num_visible_tiles, num_progs_n, num_stages=STAGES):
        columns = tile * BLOCK_N + column_offsets
        live = (columns < max_visible) & (columns < num_columns)
        logical_page = tl.minimum(columns // PAGE_SIZE, PAGE_TABLE_WIDTH - 1)
        page_offset = columns % PAGE_SIZE
        physical_page = tl.load(
            page_table_ptr + table_row * stride_table_row + logical_page,
            mask=live,
            other=0,
        )
        physical_page = tl.maximum(physical_page, 0)
        keys = tl.load(
            k_cache_ptr
            + physical_page[:, None].to(tl.int64) * stride_cache_page
            + page_offset[:, None] * stride_cache_tok
            + dims[None, :],
            mask=live[:, None] & (dims[None, :] < HEAD_DIM),
            other=0.0,
            eviction_policy="evict_first",
        )
        scores = tl.dot(keys, query, out_dtype=tl.float32)
        scores = tl.where(valid_query[None, :], tl.maximum(scores, 0.0), 0.0)
        scores = tl.reshape(scores, (BLOCK_N, N_ROWS, NUM_HEADS_PADDED))
        summed = tl.sum(scores, axis=2) * inv_scale
        tl.store(
            logits_ptr
            + rows[None, :].to(tl.int64) * stride_logits_row
            + columns[:, None],
            summed,
            mask=valid_query_offsets[None, :]
            & (visible[None, :] > MIN_SCORED_LEN)
            & (columns[:, None] < num_columns)
            & (columns[:, None] < visible[None, :]),
        )


def triton_qsa_mqa_decode_uniform(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
    max_model_len: int,
    score_scale: Optional[float] = None,
    *,
    min_scored_len: int = 0,
    rows_per_request: int = 1,
    num_query_heads: Optional[int] = None,
    align_logits: bool = True,
) -> torch.Tensor:
    """Blackwell (SM100/SM103) uniform-batch paged MQA decode sharing K-cache loads."""
    _validate_decode_inputs(q, k_cache, page_table, context_lens)
    num_rows, padded_heads, head_dim = q.shape
    num_heads = padded_heads if num_query_heads is None else num_query_heads
    if rows_per_request <= 0:
        raise ValueError(
            "Uniform QSA MQA decode requires rows_per_request > 0, "
            f"got {rows_per_request}"
        )
    if num_heads <= 0 or num_heads > padded_heads:
        raise ValueError(
            f"Uniform QSA MQA decode requires 0 < num_query_heads <= {padded_heads}, "
            f"got {num_heads}"
        )
    if num_rows % rows_per_request != 0:
        raise ValueError(
            f"Uniform QSA MQA decode requires rows ({num_rows}) divisible by "
            f"rows_per_request ({rows_per_request})"
        )
    padded_width = (max_model_len + 3) // 4 * 4 if align_logits else max_model_len
    if min_scored_len > 0:
        logits = torch.empty(
            (num_rows, padded_width), dtype=torch.float32, device=q.device
        )
    else:
        logits = torch.full(
            (num_rows, padded_width),
            -float("inf"),
            dtype=torch.float32,
            device=q.device,
        )
    if num_rows == 0 or max_model_len == 0 or page_table.shape[1] == 0:
        return logits[:, :max_model_len]

    scoring_dtype = _scoring_dtype(q, k_cache)
    q_in = q[:, :num_heads, :]
    if q_in.dtype != scoring_dtype:
        q_in = q_in.to(scoring_dtype)
    if q_in.stride(2) != 1:
        q_in = q_in.contiguous()
    k_in = k_cache.to(scoring_dtype).contiguous()
    pt_in = page_table.to(device=q.device, dtype=torch.int32).contiguous()
    lens_in = context_lens.to(device=q.device, dtype=torch.int32).contiguous()

    page_size = int(k_in.shape[1])
    page_table_width = int(pt_in.shape[1])
    num_requests = num_rows // rows_per_request
    columns = min(page_table_width * page_size, max_model_len)
    grid = (
        num_requests,
        _uniform_decode_grid_n(num_requests, columns, q.device),
    )
    inv_scale = 1.0 / float(score_scale or math.sqrt(head_dim))
    dql_pad = triton.next_power_of_2(rows_per_request)
    nh_pad = triton.next_power_of_2(num_heads)
    n_dot = max(16, dql_pad * nh_pad)
    # FP8 tl.dot requires K >= 32.
    block_d = max(32, triton.next_power_of_2(head_dim))
    _qsa_mqa_paged_uniform_kernel[grid](
        q_in,
        k_in,
        pt_in,
        lens_in,
        logits,
        inv_scale,
        q_in.stride(0),
        q_in.stride(1),
        k_in.stride(0),
        k_in.stride(1),
        pt_in.stride(0),
        logits.stride(0),
        PAGE_SIZE=page_size,
        PAGE_TABLE_WIDTH=page_table_width,
        MAX_MODEL_LEN=max_model_len,
        NUM_HEADS=num_heads,
        NUM_HEADS_PADDED=nh_pad,
        HEAD_DIM=head_dim,
        BLOCK_D=block_d,
        DECODE_QUERY_LEN=rows_per_request,
        N_DOT=n_dot,
        BLOCK_N=_DECODE_UNIFORM_BLOCK_N,
        MIN_SCORED_LEN=min_scored_len,
        STAGES=2,
        num_warps=1 if scoring_dtype == torch.float8_e4m3fn else 2,
    )
    return logits[:, :max_model_len]
