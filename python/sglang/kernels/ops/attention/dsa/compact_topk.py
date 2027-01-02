"""Lossless transport of ragged top-k positions in an uneven TP gather."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import GroupCoordinator


@triton.jit
def _pack(ids, low, packed, BITS: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, 2048)
    value = tl.load(ids + row * 2048 + col)
    # The first 4096 bytes of each row hold the low words. Mask before
    # narrowing so -1 encodes as all ones in either representation.
    tl.store(low + row * (128 * BITS) + col, (value & 65535).to(tl.int16))
    if BITS == 18:
        high = ((value >> 16) & 3) << (2 * (col % 4))
        tail = tl.sum(tl.reshape(high, (512, 4)), axis=1)
        tl.store(packed + row * 4608 + 4096 + tl.arange(0, 512), tail.to(tl.uint8))


@triton.jit
def _unpack(low, packed, ids, BITS: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, 2048)
    value = tl.load(low + row * (128 * BITS) + col).to(tl.int32) & 65535
    if BITS == 18:
        tail = tl.load(packed + row * 4608 + 4096 + col // 4).to(tl.int32)
        value = value | (((tail >> (2 * (col % 4))) & 3) << 16)
    tl.store(ids + row * 2048 + col, tl.where(value == (1 << BITS) - 1, -1, value))


def gather_ragged_topk(
    group: GroupCoordinator,
    local: torch.Tensor,
    sizes: list[int],
    output: torch.Tensor,
    num_keys: int,
) -> None:
    """Gather contiguous int32 rows with indices in [-1, num_keys).

    Only ragged positions have this bound. Paged indices may name arbitrary
    physical slots. Choose the encoding from group-wide metadata so ranks
    with different numbers of rows always issue the same collective.
    """
    if (
        local.ndim != 2
        or output.ndim != 2
        or local.shape[1] != output.shape[1]
        or not local.is_cuda
        or local.device != output.device
        or local.dtype != torch.int32
        or output.dtype != torch.int32
        or not local.is_contiguous()
        or not output.is_contiguous()
        or output.shape[0] != sum(sizes)
        or local.shape[0] != sizes[group.rank_in_group]
    ):
        raise ValueError("Expected contiguous CUDA int32 rows matching the TP split")
    if not 0 < num_keys < 1 << 18 or output.shape[1] != 2048:
        group.all_gatherv(local, sizes=sizes, output=output)
        return

    bits = 16 if num_keys < 1 << 16 else 18
    row_bytes = 2048 * bits // 8
    packed = local.new_empty((local.shape[0], row_bytes), dtype=torch.uint8)
    gathered = output.new_empty((output.shape[0], row_bytes), dtype=torch.uint8)
    if local.shape[0]:
        _pack[(local.shape[0],)](local, packed.view(torch.int16), packed, bits)
    group.all_gatherv(packed, sizes=sizes, output=gathered)
    if output.shape[0]:
        _unpack[(output.shape[0],)](gathered.view(torch.int16), gathered, output, bits)
