"""Translate committed cache locations to the draft SWA pool."""

import torch
import triton
import triton.language as tl


@triton.jit
def _committed_swa_locations(
    LOC,
    MAP,
    LENS,
    OUT,
    N: tl.constexpr,
    WIDTH: tl.constexpr,
    MAP_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    length = tl.load(LENS + i // WIDTH, i < N, other=0)
    committed = (i < N) & (i % WIDTH < length)
    loc = tl.load(LOC + i, committed, other=0).to(tl.int64)
    # Preserve torch indexing for an unused negative location.
    loc = tl.where(loc < 0, loc + MAP_SIZE, loc)
    swa = tl.load(MAP + loc, committed, other=-1).to(tl.int32)
    tl.store(OUT + i, swa, i < N)


def committed_swa_locations(cache_loc, full_to_swa_mapping, commit_lens, width):
    assert cache_loc.numel() == commit_lens.numel() * width
    out = torch.empty_like(cache_loc, dtype=torch.int32)
    if cache_loc.numel():
        _committed_swa_locations[(triton.cdiv(cache_loc.numel(), 256),)](
            cache_loc,
            full_to_swa_mapping,
            commit_lens,
            out,
            cache_loc.numel(),
            width,
            full_to_swa_mapping.numel(),
            256,
        )
    return out


@triton.jit
def _committed_swa_ring_locations(
    SLOT,
    POS,
    FINAL_POS,
    LENS,
    OUT,
    N,
    RING: tl.constexpr,
    WIN: tl.constexpr,
    WIDTH: tl.constexpr,
    HAS_FINAL_POS: tl.constexpr,
    HAS_COMMIT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    pos = tl.load(POS + i, mask=mask, other=0).to(tl.int64)
    slot = tl.load(SLOT + i, mask=mask, other=0).to(tl.int64)
    keep = mask
    if HAS_FINAL_POS:
        fpos = tl.load(FINAL_POS + i, mask=mask, other=0).to(tl.int64)
        keep = keep & (pos > (fpos - WIN))
    if HAS_COMMIT:
        length = tl.load(LENS + i // WIDTH, mask=mask, other=0).to(tl.int64)
        keep = keep & ((i % WIDTH) < length)
    # Match PyTorch floor-modulo semantics for any negative position.
    rem = pos % RING
    rem = tl.where(rem < 0, rem + RING, rem)
    loc = (slot * RING + rem).to(tl.int32)
    tl.store(OUT + i, tl.where(keep, loc, -1), mask=mask)


def committed_swa_ring_locations(
    state_slot: torch.Tensor,
    positions: torch.Tensor,
    ring_size: int,
    sliding_window: int,
    final_pos: torch.Tensor | None = None,
    commit_lens: torch.Tensor | None = None,
    width: int = 1,
) -> torch.Tensor:
    """Compute per-token SWA ring row indices with window and commit masks in one launch."""
    n = positions.numel()
    assert state_slot.numel() == n, (
        f"state_slot has {state_slot.numel()} elements, expected {n}"
    )
    has_final_pos = final_pos is not None
    if has_final_pos:
        assert final_pos.numel() == n, (
            f"final_pos has {final_pos.numel()} elements, expected {n}"
        )
    has_commit = commit_lens is not None
    if has_commit:
        assert width > 0 and commit_lens.numel() * width == n, (
            f"commit_lens ({commit_lens.numel()}) * width ({width}) != {n}"
        )
    out = torch.empty((n,), dtype=torch.int32, device=positions.device)
    if n == 0:
        return out
    _committed_swa_ring_locations[(triton.cdiv(n, 256),)](
        state_slot,
        positions,
        final_pos if has_final_pos else positions,
        commit_lens if has_commit else positions,
        out,
        n,
        RING=ring_size,
        WIN=sliding_window,
        WIDTH=width if has_commit else 1,
        HAS_FINAL_POS=has_final_pos,
        HAS_COMMIT=has_commit,
        BLOCK=256,
    )
    return out
