import torch
import triton
import triton.language as tl


@triton.jit
def rotl32(x, r: tl.constexpr) -> tl.uint32:
    """
    rotate left 32-bit integer x by r bits
    e.g. x = 01110001, r = 2 -> 11000101
    """
    x = x.to(tl.uint64)
    return ((x << r) | (x >> (32 - r))) & 0xFFFFFFFF


@triton.jit
def fmix32(h: tl.uint32) -> tl.uint32:
    """
    final mix of 32-bit hash value for MurmurHash
    """
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & 0xFFFFFFFF
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & 0xFFFFFFFF
    h ^= h >> 16
    return h


@triton.jit
def murmur3_mix(h: tl.uint32, k: tl.uint32) -> tl.uint32:
    """
    Mixes a 32-bit key into the hash state.
    """
    c1: tl.uint32 = 0xCC9E2D51
    c2: tl.uint32 = 0x1B873593
    r1: tl.constexpr = 15
    r2: tl.constexpr = 13
    mm: tl.uint32 = 5
    nn: tl.uint32 = 0xE6546B64

    k = (k * c1) & 0xFFFFFFFF
    k = rotl32(k, r1)
    k = (k * c2) & 0xFFFFFFFF
    h ^= k
    h = rotl32(h, r2)
    h = (h * mm + nn) & 0xFFFFFFFF
    return h


@triton.jit
def murmur_hash32_kernel(
    seed_ptr,
    positions_ptr,
    col_indices_ptr,
    output_ptr,
    num_rows,
    num_cols,
    BLOCK_SIZE: tl.constexpr,
):
    """
    MurmurHash 32-bit implementation for Triton.
    Reference:
    - https://medium.com/@thealonemusk/murmurhash-the-scrappy-algorithm-that-secretly-powers-half-the-internet-2d3f79b4509b
    - https://en.wikipedia.org/wiki/MurmurHash

    We treat 64-bit seed, 32-bit position, and 32-bit col_index as 4 4-byte blocks, and bit-blend them together.
    """
    pid_row = tl.program_id(0)
    pid_col = tl.program_id(1)

    row_idx = pid_row
    col_offsets = pid_col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < num_cols

    # Load inputs
    seed = tl.load(seed_ptr + row_idx).to(tl.uint64)
    pos = tl.load(positions_ptr + row_idx).to(tl.uint32)
    col = tl.load(col_indices_ptr + col_offsets, mask=mask, other=0).to(tl.uint32)

    h: tl.uint32 = 0  # hash accumulator

    # Process seed_low
    k: tl.uint32 = (seed & 0xFFFFFFFF).to(tl.uint32)
    h = murmur3_mix(h, k)

    # Process seed_high
    k = ((seed >> 32) & 0xFFFFFFFF).to(tl.uint32)
    h = murmur3_mix(h, k)

    # Process position block starting from seed32
    h = murmur3_mix(h, pos)

    # Process col block
    h = murmur3_mix(h, col)

    # Finalize (len=16 for seed + pos + col)
    h ^= 16
    h = fmix32(h)

    # Store result as uint32
    tl.store(output_ptr + row_idx * num_cols + col_offsets, h, mask=mask)


def murmur_hash32(seed, positions, col_indices):
    assert seed.shape == positions.shape, (
        "Seed and positions must have the same shape (n,)"
    )
    assert len(seed.shape) == 1 and len(col_indices.shape) == 1, (
        f"Inputs must be 1D tensors {seed.shape=} {col_indices.shape=}"
    )
    device = seed.device
    if device.type == "cpu":
        import sgl_kernel  # noqa: F401

        return torch.ops.sgl_kernel.murmur_hash32_cpu.default(
            seed, positions, col_indices
        )
    if device.type == "mlu":
        from sglang.srt.hardware_backend.mlu.sampling.murmur_hash import (
            murmur_hash32 as murmur_hash32_mlu,
        )

        return murmur_hash32_mlu(seed, positions, col_indices)

    n = seed.shape[0]
    m = col_indices.shape[0]
    hashed = torch.empty((n, m), dtype=torch.uint32, device=device)

    BLOCK_SIZE = 1024
    grid = (n, triton.cdiv(m, BLOCK_SIZE))
    murmur_hash32_kernel[grid](
        seed, positions, col_indices, hashed, n, m, BLOCK_SIZE=BLOCK_SIZE
    )
    return hashed


@triton.jit
def _gumbel_f64_from_seed_pos_col(
    seed: tl.uint64, pos: tl.uint32, col: tl.uint32
) -> tl.float64:
    """Bit-identical FP64 Gumbel noise matching sampler.multinomial_with_seed."""
    h: tl.uint32 = 0
    h = murmur3_mix(h, (seed & 0xFFFFFFFF).to(tl.uint32))
    h = murmur3_mix(h, ((seed >> 32) & 0xFFFFFFFF).to(tl.uint32))
    h = murmur3_mix(h, pos)
    h = murmur3_mix(h, col)
    h ^= 16
    h = fmix32(h)
    divisor = tl.full((), 4294967295, tl.uint32).to(tl.float64)
    x = h.to(tl.float64) / divisor
    log_x = tl.extra.cuda.libdevice.log(x)
    log_x = tl.maximum(log_x, -1.7976931348623157e308)
    log_x = tl.minimum(log_x, -(2.0**-32))
    return -tl.extra.cuda.libdevice.log(-log_x)


@triton.jit
def _seeded_topp_cand_gumbel_kernel(
    top_vals_ptr,
    top_idx_ptr,
    top_ps_ptr,
    seeds_ptr,
    positions_ptr,
    out_ptr,
    fallback_ptr,
    top_stride,
    K_CAND: tl.constexpr,
):
    """Evaluate top-1025 candidate set for seeded pure top-p sampling.

    Writes the sampled token id when the surviving nucleus fits strictly inside
    K_CAND with no ties and no FP32 cumsum boundary ambiguity; otherwise sets
    fallback_ptr[row] = 1 so the caller runs exact full-sort sampling for it.
    """
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, K_CAND)
    base = row * top_stride
    vals = tl.load(top_vals_ptr + base + col).to(tl.float32)
    next_vals = tl.load(top_vals_ptr + base + col + 1).to(tl.float32)
    top_p = tl.load(top_ps_ptr + row).to(tl.float32)

    csum = tl.cumsum(vals, axis=0)
    prefix = csum - vals
    alive = prefix <= top_p
    total_cand = tl.sum(tl.where(col == (K_CAND - 1), csum, 0.0), axis=0)
    mass_ok = total_cand > (top_p + 1e-6)
    no_tie = tl.sum((alive & (vals <= next_vals)).to(tl.int32), axis=0) == 0
    bnd_ok = (
        tl.sum(((vals > 0.0) & (tl.abs(prefix - top_p) <= 1e-6)).to(tl.int32), axis=0)
        == 0
    )
    ok = mass_ok & no_tie & bnd_ok
    tl.store(fallback_ptr + row, tl.where(ok, 0, 1).to(tl.uint8))

    seed = tl.load(seeds_ptr + row).to(tl.uint64)
    pos = tl.load(positions_ptr + row).to(tl.uint32)
    gumbel = _gumbel_f64_from_seed_pos_col(seed, pos, col.to(tl.uint32))
    # Match top_k_top_p_min_p_sampling_from_probs_torch: promote to FP64 before log.
    lp = tl.extra.cuda.libdevice.log(vals.to(tl.float64))
    score = tl.where(alive, gumbel + lp, -float("inf"))
    best_rank = tl.argmax(score, axis=0)
    token_id = tl.load(top_idx_ptr + base + best_rank).to(tl.int32)
    tl.store(out_ptr + row, tl.where(ok, token_id, -1))


@triton.jit
def _seeded_multinomial_f64_kernel(
    probs_ptr,
    seeds_ptr,
    positions_ptr,
    partial_score_ptr,
    partial_idx_ptr,
    row_stride,
    num_cols,
    num_splits,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused 2D-split FP64 Gumbel-max matching multinomial_with_seed(log(probs))."""
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1).to(tl.int64)
    seed = tl.load(seeds_ptr + row).to(tl.uint64)
    pos = tl.load(positions_ptr + row).to(tl.uint32)
    base = row * row_stride

    tiles_total = tl.cdiv(num_cols, BLOCK_SIZE)
    tiles_per_split = tl.cdiv(tiles_total, num_splits)
    t_start = split * tiles_per_split
    t_end = tl.minimum(t_start + tiles_per_split, tiles_total)

    best_score = tl.full((), -float("inf"), tl.float64)
    best_col = tl.full((), 0, tl.int64)
    offs = tl.arange(0, BLOCK_SIZE)
    for tile in tl.range(t_start, t_end):
        start = tile * BLOCK_SIZE
        col = start + offs
        mask = col < num_cols
        p = tl.load(probs_ptr + base + col, mask=mask, other=0.0).to(tl.float64)
        gumbel = _gumbel_f64_from_seed_pos_col(seed, pos, col.to(tl.uint32))
        lp = tl.extra.cuda.libdevice.log(p)
        score = tl.where(mask, gumbel + lp, -float("inf"))
        tile_idx = tl.argmax(score, axis=0)
        tile_score = tl.max(score, axis=0)
        better = tile_score > best_score
        best_score = tl.where(better, tile_score, best_score)
        best_col = tl.where(better, start + tile_idx.to(tl.int64), best_col)
    out_off = row * num_splits + split
    tl.store(partial_score_ptr + out_off, best_score)
    tl.store(partial_idx_ptr + out_off, best_col)


def _seeded_multinomial_f64(
    probs: torch.Tensor, seeds: torch.Tensor, positions: torch.Tensor
) -> torch.Tensor:
    """Fused CUDA FP64 Gumbel-max over filtered non-negative probabilities."""
    batch_size, num_cols = probs.shape
    block_size = 1024
    num_tiles = triton.cdiv(num_cols, block_size)
    # Use enough splits to keep SMs busy for small fallback counts (1..4 rows).
    num_splits = min(num_tiles, 32 if batch_size <= 8 else 16)
    partial_score = torch.empty(
        (batch_size, num_splits), dtype=torch.float64, device=probs.device
    )
    partial_idx = torch.empty(
        (batch_size, num_splits), dtype=torch.int64, device=probs.device
    )
    _seeded_multinomial_f64_kernel[(batch_size, num_splits)](
        probs,
        seeds,
        positions,
        partial_score,
        partial_idx,
        probs.stride(0),
        num_cols,
        num_splits,
        BLOCK_SIZE=block_size,
        num_warps=4,
    )
    if num_splits == 1:
        return partial_idx
    best_split = torch.argmax(partial_score, dim=1, keepdim=True)
    return torch.gather(partial_idx, dim=1, index=best_split)


def seeded_top_p_sampling_cuda(
    probs: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
    seeds: torch.Tensor,
    positions: torch.Tensor,
    fallback_filter_fn,
) -> torch.Tensor:
    """Fast-path seeded pure top-p sampling via top-1025 sort + exact fallback."""
    batch_size = probs.shape[0]
    if probs.ndim != 2 or probs.shape[-1] <= 1025:
        raise ValueError(
            f"seeded_top_p_sampling_cuda expects 2D probs with width > 1025, got {tuple(probs.shape)}"
        )
    if top_ps.ndim != 1 or top_ps.shape[0] != batch_size:
        raise ValueError(
            f"top_ps must have shape ({batch_size},), got {tuple(top_ps.shape)}"
        )
    if seeds.ndim != 1 or seeds.shape[0] != batch_size:
        raise ValueError(
            f"seeds must have shape ({batch_size},), got {tuple(seeds.shape)}"
        )
    if positions.ndim != 1 or positions.shape[0] != batch_size:
        raise ValueError(
            f"positions must have shape ({batch_size},), got {tuple(positions.shape)}"
        )
    top_ps = top_ps.contiguous()
    seeds = seeds.contiguous()
    positions = positions.contiguous()
    top_vals, top_idx = torch.topk(probs, k=1025, dim=-1, sorted=True)
    out = torch.empty(batch_size, dtype=torch.int32, device=probs.device)
    fallback = torch.empty(batch_size, dtype=torch.uint8, device=probs.device)
    _seeded_topp_cand_gumbel_kernel[(batch_size,)](
        top_vals,
        top_idx,
        top_ps,
        seeds,
        positions,
        out,
        fallback,
        top_vals.stride(0),
        K_CAND=1024,
        num_warps=4,
    )
    if fallback.any().item():
        # Preserve the full batch geometry so torch.cumsum matches the exact
        # rounding order of the uncompacted fallback path on boundary rows.
        probs_sort, probs_idx = probs.sort(dim=-1, descending=True)
        fallback_filter_fn(probs_sort, top_ks, top_ps, min_ps, False)
        sampled_index = _seeded_multinomial_f64(probs_sort, seeds, positions)
        fb_out = (
            torch.gather(probs_idx, dim=1, index=sampled_index).view(-1).to(torch.int32)
        )
        out = torch.where(fallback.bool(), fb_out, out)
    return out
