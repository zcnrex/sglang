from __future__ import annotations

from collections.abc import Sequence

import torch
import triton
import triton.language as tl


@triton.jit(
    do_not_specialize=[
        "draft_token_num",
        "tree_row_stride",
        "tree_req_stride",
    ]
)
def _concat_varlen_prefix_tree_mask_kernel(
    tree_mask_ptr,
    seq_lens_ptr,
    row_offsets_ptr,
    out_ptr,
    draft_token_num,
    tree_req_stride,
    tree_row_stride,
    BLOCK_COLS: tl.constexpr,
):
    req_id = tl.program_id(0).to(tl.int64)
    d = tl.program_id(1).to(tl.int64)
    col_blk = tl.program_id(2).to(tl.int64)

    seq_len = tl.load(seq_lens_ptr + req_id).to(tl.int64)
    row_width = seq_len + draft_token_num
    cols = col_blk * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    in_row = cols < row_width

    is_tree = cols >= seq_len
    tree_col = tl.where(is_tree, cols - seq_len, 0)
    tree_val = tl.load(
        tree_mask_ptr + req_id * tree_req_stride + d * tree_row_stride + tree_col,
        mask=in_row & is_tree,
        other=True,
    )
    out_val = tl.where(is_tree, tree_val, True)
    req_out_base = tl.load(row_offsets_ptr + req_id).to(tl.int64)
    out_off = req_out_base + d * row_width + cols
    tl.store(out_ptr + out_off, out_val, mask=in_row)


def concat_varlen_prefix_tree_mask(
    tree_mask: torch.Tensor,
    seq_lens_cpu: Sequence[int],
    bs: int,
    draft_token_num: int,
) -> torch.Tensor:
    """Build flattened ``[sum((seq_lens[i] + D) * D)]`` bool full mask in one launch.

    Reads the device-resident ``tree_mask`` (shape ``[bs * D * D]`` bool)
    directly and prepends ``seq_lens[i]`` True prefix columns per row, replacing
    the per-request ``torch.ones`` + H2D copy + ``torch.cat`` loop.
    """
    device = tree_mask.device
    if bs == 0:
        return torch.empty((0,), dtype=torch.bool, device=device)

    offsets = [0]
    max_width = draft_token_num
    seq_lens_list = []
    for i in range(bs):
        sl = int(seq_lens_cpu[i])
        seq_lens_list.append(sl)
        w = sl + draft_token_num
        if w > max_width:
            max_width = w
        offsets.append(offsets[-1] + w * draft_token_num)
    total_elems = offsets[-1]

    seq_lens_t = torch.tensor(seq_lens_list, dtype=torch.int64, device=device)
    offsets_t = torch.tensor(offsets[:-1], dtype=torch.int64, device=device)
    out = torch.empty((total_elems,), dtype=torch.bool, device=device)

    block_cols = 512 if max_width >= 512 else triton.next_power_of_2(max_width)
    block_cols = max(block_cols, 64)
    grid = (bs, draft_token_num, triton.cdiv(max_width, block_cols))
    _concat_varlen_prefix_tree_mask_kernel[grid](
        tree_mask,
        seq_lens_t,
        offsets_t,
        out,
        draft_token_num,
        draft_token_num * draft_token_num,
        draft_token_num,
        BLOCK_COLS=block_cols,
        num_warps=4,
    )
    return out
