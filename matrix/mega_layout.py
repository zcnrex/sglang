"""Transpose 16-byte vectors within the BF16 MegaMoE L2 epilogue scratchpad."""

from hashlib import sha256

import numpy as np
from choices import choose, peak

# The two address expressions, STSM, barrier and metadata lookup form one unit.
REGION = "5d011dda86be9f2fd8daac82e67184fcdb02c8bb0cd5682e8d2d3ad8c1ea135d"


def _waves():
    # Each store atom has four warps, eight rows and sixteen float4 columns.
    warp, lane = np.divmod(np.arange(128), 32)
    rows = np.stack((lane % 8, 2 * warp + lane // 16))
    cols = np.stack((4 * warp + lane // 8, lane % 16))
    return rows.reshape(2, 16, 8), cols.reshape(2, 16, 8)


def select_layout(model: bool):
    """Choose a column-major XOR mask. Return (mask, [store, load] peaks)."""
    rows, cols = _waves()
    if not model:
        costs = []
        for mask in range(8):
            groups = rows ^ (cols & mask)
            costs.append(
                tuple(max(np.bincount(wave).max() for wave in op) for op in groups)
            )
        return min(range(8), key=lambda i: max(costs[i])), costs

    bits = 1 << np.arange(3)
    a = ((rows[..., None] & bits) != 0).astype(float)
    b = ((cols[..., None] & bits) != 0).astype(float)
    masks = (np.arange(8)[:, None, None, None, None] & bits) != 0
    flip = np.maximum(0, b + masks - 1)
    banks = (a + flip - 2 * np.maximum(0, a + flip - 1)) @ bits
    # One 16-byte vector occupies four banks. Pool the eight lanes of each
    # 128-byte wave by bank quartet, then repeatedly reduce to its worst count.
    one_hot = np.maximum(0, 1 - np.abs(banks[..., None] - np.arange(8)))
    counts = (np.full(8, 1 / 8) @ one_hot) * 8
    peaks = peak(counts.reshape(16, -1)).reshape(8, 2)
    return choose(peak(peaks)), [tuple(row) for row in peaks.astype(int)]


def layout(header: str, block_m: int, store_l2: int, model: bool) -> str:
    """Replace both offsets in the audited 128-column BF16 epilogue."""
    if (
        block_m % 16
        or block_m <= 0
        or store_l2 <= 0
        or store_l2 % 8
        or block_m % (2 * store_l2)
    ):
        raise ValueError("Expected two warpgroups and whole 8-row L2 atoms")
    start = header.index("uint32_t row = lane_idx % 8;")
    end = header.index("const auto packed = ptx::ld_shared(", start)
    region = header[start:end]
    expected = (
        "kNumBankGroupBytes = 16u;",
        "ATOM_M = 8;",
        "warp_idx_in_wg = epilogue_warp_idx % 4;",
    )
    if (
        sha256(region.encode()).hexdigest() != REGION
        or header.count(region) != 1
        or any(header.count(key) != 1 for key in expected)
    ):
        raise ValueError("Unexpected MegaMoE L2 epilogue")

    mask, costs = select_layout(model)
    if costs[mask] != (1, 1):
        raise ValueError("L2 layout has a modeled bank conflict")
    rows, cols = _waves()
    # Compare both directions against the original logical coordinates.
    physical = 8 * cols + (rows ^ (cols & mask))
    logical = 16 * rows + cols
    indices = physical.reshape(2, 128)
    if np.any(np.sort(indices) != np.arange(128)):
        raise ValueError("L2 scratchpad alias")
    written = logical[0].ravel()[np.argsort(indices[0])]
    if not np.array_equal(written[indices[1]], logical[1].ravel()):
        raise ValueError("Unmatched L2 reader")

    for anchor, atom, col, low in (
        (
            "(warp_idx_in_wg / 2) * STORE_BLOCK_M_L2",
            "i",
            "warp_idx_in_wg * 4 + lane_idx / 8",
            f"row ^ (col & {mask}u)",
        ),
        (
            "(lane_idx % 16 / 8) * STORE_BLOCK_M_L2",
            "j",
            "lane_idx % 16",
            f"row_in_atom ^ (bank_group_idx & {mask}u)",
        ),
    ):
        i = region.index(anchor)
        j = region.index(";", i)
        offset = f"(({atom} * 16 + {col}) * 8 + ({low})) * kNumBankGroupBytes"
        region = region[:i] + offset + region[j:]
    return header[:start] + region + header[end:]
