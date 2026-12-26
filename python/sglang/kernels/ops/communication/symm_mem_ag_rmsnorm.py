# SPDX-License-Identifier: Apache-2.0
"""Fused symmetric-memory ``multimem.st`` all-gather + RMSNorm Triton kernel."""

from typing import Any

import torch
import triton
import triton.language as tl

_FUSED_NORM_MAX_BLOCKS = 8


@triton.jit
def _multimem_st_128(multicast_ptrs, x, y, z, w, mask):
    return tl.inline_asm_elementwise(
        """
        {
            .reg .pred %p0;
            setp.eq.s32 %p0, $6, 1;
            @!%p0 bra end;
            multimem.st.relaxed.sys.global.v4.f32 [$1], {$2, $3, $4, $5};
            end:
        }
        """,
        "=r,l,r,r,r,r,r",
        args=[multicast_ptrs, x, y, z, w, mask.to(tl.int32)],
        dtype=(tl.uint32),
        is_pure=False,
        pack=1,
    )


@triton.jit
def _local_ld_128(in_ptr, mask):
    return tl.inline_asm_elementwise(
        """
        {
            .reg .pred %p0;
            setp.eq.s32 %p0, $5, 1;
            @!%p0 bra end;
            ld.relaxed.sys.global.v4.b32 {$0, $1, $2, $3}, [$4];
            end:
        }
        """,
        "=r,=r,=r,=r,l,r",
        args=[in_ptr, mask.to(tl.int32)],
        dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def _get_tid():
    return tl.inline_asm_elementwise(
        """
        mov.u32 $0, %tid.x;
        mov.u32 $1, %tid.y;
        mov.u32 $2, %tid.z;
        """,
        "=r,=r,=r",
        [],
        dtype=(tl.uint32, tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def _get_ntid():
    return tl.inline_asm_elementwise(
        """
        mov.u32 $0, %ntid.x;
        mov.u32 $1, %ntid.y;
        mov.u32 $2, %ntid.z;
        """,
        "=r,=r,=r",
        [],
        dtype=(tl.uint32, tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def _get_flat_tid():
    tid_x, tid_y, tid_z = _get_tid()
    ntid_x, ntid_y, _ = _get_ntid()
    return tid_z * ntid_y * ntid_x + tid_y * ntid_x + tid_x


@triton.jit
def _sync_threads():
    tl.inline_asm_elementwise(
        "bar.sync 0;", "=r", [], dtype=tl.int32, is_pure=False, pack=1
    )


@triton.jit
def _fence_proxy_alias():
    tl.inline_asm_elementwise(
        "fence.proxy.alias;", "=r", [], dtype=tl.int32, is_pure=False, pack=1
    )


@triton.jit
def _send_signal(addrs):
    tl.inline_asm_elementwise(
        """
        {
            .reg .u32   %tmp32_<1>;
            .reg .pred  %p<1>;

            send_signal:
                atom.global.relaxed.sys.cas.b32 %tmp32_0, [$1], 0, 1;
                setp.eq.u32 %p0, %tmp32_0, 0;
                @!%p0 bra send_signal;
        }
        """,
        "=r, l",
        [addrs],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _send_signal_release(addrs):
    tl.inline_asm_elementwise(
        """
        {
            .reg .u32   %tmp32_<1>;
            .reg .pred  %p<1>;

            send_signal:
                atom.global.release.sys.cas.b32 %tmp32_0, [$1], 0, 1;
                setp.eq.u32 %p0, %tmp32_0, 0;
                @!%p0 bra send_signal;
        }
        """,
        "=r, l",
        [addrs],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _wait_signal(addrs):
    tl.inline_asm_elementwise(
        """
        {
            .reg .u32   %tmp32_<1>;
            .reg .pred  %p<1>;

            wait_signal:
                atom.global.sys.relaxed.cas.b32 %tmp32_0, [$1], 1, 0;
                setp.eq.u32 %p0, %tmp32_0, 1;
                @!%p0 bra wait_signal;
        }
        """,
        "=r, l",
        [addrs],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _wait_signal_acquire(addrs):
    tl.inline_asm_elementwise(
        """
        {
            .reg .u32   %tmp32_<1>;
            .reg .pred  %p<1>;

            wait_signal:
                atom.global.sys.acquire.cas.b32 %tmp32_0, [$1], 1, 0;
                setp.eq.u32 %p0, %tmp32_0, 1;
                @!%p0 bra wait_signal;
        }
        """,
        "=r, l",
        [addrs],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _blockwise_barrier(
    signal_pad_ptrs,
    rank: tl.constexpr,
    world_size: tl.constexpr,
    sem: tl.constexpr,
):
    block_id = (
        tl.program_id(2) * tl.num_programs(1) * tl.num_programs(0)
        + tl.program_id(1) * tl.num_programs(0)
        + tl.program_id(0)
    )
    flat_tid = _get_flat_tid()

    remote_ranks = tl.arange(0, world_size)
    signal_pad_ptrs = signal_pad_ptrs.to(tl.pointer_type(tl.uint64))
    remote_signal_pad_addrs = tl.load(signal_pad_ptrs + remote_ranks).to(
        tl.pointer_type(tl.uint32)
    )
    send_addrs = remote_signal_pad_addrs + block_id * world_size + rank

    local_signal_pad_addr = tl.load(signal_pad_ptrs + rank).to(
        tl.pointer_type(tl.uint32)
    )
    wait_addrs = local_signal_pad_addr + block_id * world_size + remote_ranks

    if flat_tid < world_size:
        if sem == "relaxed":
            _send_signal(send_addrs)
            _wait_signal(wait_addrs)
        else:
            _send_signal_release(send_addrs)
            _wait_signal_acquire(wait_addrs)


@triton.jit
def _all_gather_rmsnorm_kernel_inner(
    input_ptr,
    multicast_ptr,
    comm_buff_ptr,
    signal_pad_ptr,
    weight_ptr,
    output_ptr,
    total_tokens,
    hidden_offset,
    eps,
    LOCAL_HIDDEN: tl.constexpr,
    TP_HIDDEN: tl.constexpr,
    TOTAL_HIDDEN: tl.constexpr,
    NORM_CHUNK: tl.constexpr,
    COPY_THREADS: tl.constexpr,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    GEMMA_NORM: tl.constexpr,
    SKIP_ENTRY_SYNC: tl.constexpr,
) -> None:
    if SKIP_ENTRY_SYNC == 0:
        _blockwise_barrier(signal_pad_ptr, RANK, WORLD_SIZE, sem="relaxed")
        _sync_threads()

    pid = tl.program_id(axis=0)
    num_pids = tl.num_programs(axis=0)
    tid = _get_flat_tid()
    chunks_per_row: tl.constexpr = LOCAL_HIDDEN // 8
    total_hidden_chunks: tl.constexpr = TOTAL_HIDDEN // 8
    hidden_offset_chunks = hidden_offset // 8

    # Each CTA pushes all rows it owns so the per-CTA barrier guarantees
    # every shard of those rows has landed before the row-wise RMSNorm runs.
    total_owned = (total_tokens - 1 - pid) // num_pids + 1 if pid < total_tokens else 0
    total_chunks = total_owned * chunks_per_row
    c_start = 0
    while c_start < total_chunks:
        idx = c_start + tid
        mask = idx < total_chunks
        local_r = idx // chunks_per_row
        col_chunk = idx % chunks_per_row
        row = pid + local_r * num_pids
        in_ptr = (
            input_ptr.to(tl.pointer_type(tl.uint64))
            + (row * chunks_per_row + col_chunk) * 2
        )
        out_chunk = row * total_hidden_chunks + hidden_offset_chunks + col_chunk
        out_ptr = (
            multicast_ptr.to(tl.int64).to(tl.pointer_type(tl.uint64)) + out_chunk * 2
        )
        x, y, z, w = _local_ld_128(in_ptr, mask)
        _multimem_st_128(out_ptr, x, y, z, w, mask)
        c_start += COPY_THREADS

    # Order multicast-alias stores before the release signal and before
    # subsequent unicast-alias reads through comm_buff_ptr.
    _fence_proxy_alias()
    _sync_threads()
    _blockwise_barrier(signal_pad_ptr, RANK, WORLD_SIZE, sem="acq_rel")
    _sync_threads()
    _fence_proxy_alias()

    # Bypass L1 (.cg) so non-acquiring threads in the CTA observe remote writes.
    offs = tl.arange(0, NORM_CHUNK)
    row = pid
    while row < total_tokens:
        row_in = comm_buff_ptr + row * TOTAL_HIDDEN
        row_out = output_ptr + row * TP_HIDDEN
        acc = tl.zeros((NORM_CHUNK,), dtype=tl.float32)
        for c_off in tl.static_range(0, TP_HIDDEN, NORM_CHUNK):
            cols = c_off + offs
            m = cols < TP_HIDDEN
            xv = tl.load(row_in + cols, mask=m, other=0.0, cache_modifier=".cg").to(
                tl.float32
            )
            acc += xv * xv
        rstd = tl.rsqrt(tl.sum(acc, axis=0) / TP_HIDDEN + eps)
        for c_off in tl.static_range(0, TP_HIDDEN, NORM_CHUNK):
            cols = c_off + offs
            m = cols < TP_HIDDEN
            xv = tl.load(row_in + cols, mask=m, other=0.0, cache_modifier=".cg").to(
                tl.float32
            )
            wv = tl.load(weight_ptr + cols, mask=m, other=0.0).to(tl.float32)
            if GEMMA_NORM:
                wv = wv + 1.0
            tl.store(row_out + cols, (xv * rstd * wv).to(tl.bfloat16), mask=m)
        row += num_pids


def all_gather_rmsnorm_inner(
    state: Any,
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    tp_hidden_dim: int,
    *,
    gemma_norm: bool = False,
    skip_entry_sync: bool = False,
) -> torch.Tensor:
    """Gather ``[T, H/TP]`` BF16 shards and apply RMSNorm / GemmaRMSNorm in one
    symmetric-memory kernel launch."""
    total_tokens, local_hidden = hidden_states.shape
    hidden_offset = local_hidden * state.rank_in_group
    symm_mem_hdl = state.symm_mem_hdl
    num_blocks = min(total_tokens, _FUSED_NORM_MAX_BLOCKS)
    num_warps = 8 if total_tokens == 1 else 16
    norm_chunk = (
        2048 if tp_hidden_dim >= 2048 else triton.next_power_of_2(tp_hidden_dim)
    )
    output = torch.empty(
        (total_tokens, tp_hidden_dim),
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )
    _all_gather_rmsnorm_kernel_inner[(num_blocks, 1, 1)](
        input_ptr=hidden_states,
        multicast_ptr=symm_mem_hdl.multicast_ptr,
        comm_buff_ptr=state.comm_buff,
        signal_pad_ptr=symm_mem_hdl.signal_pad_ptrs_dev,
        weight_ptr=weight,
        output_ptr=output,
        total_tokens=total_tokens,
        hidden_offset=hidden_offset,
        eps=float(eps),
        LOCAL_HIDDEN=local_hidden,
        TP_HIDDEN=tp_hidden_dim,
        TOTAL_HIDDEN=state.hidden_dim,
        NORM_CHUNK=norm_chunk,
        COPY_THREADS=num_warps * 32,
        RANK=symm_mem_hdl.rank,
        WORLD_SIZE=symm_mem_hdl.world_size,
        GEMMA_NORM=1 if gemma_norm else 0,
        SKIP_ENTRY_SYNC=1 if skip_entry_sync else 0,
        num_warps=num_warps,
    )
    return output


__all__ = ["all_gather_rmsnorm_inner"]
