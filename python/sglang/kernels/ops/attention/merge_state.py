from typing import Optional, Tuple

import torch
import triton
import triton.language as tl


@triton.jit
def merge_state_kernel(
    output,  # [NUM_TOKENS, NUM_HEADS, HEAD_SIZE] v_merged
    output_lse,  # [NUM_TOKENS, NUM_HEADS] s_merged
    prefix_output,  # [NUM_TOKENS, NUM_HEADS, HEAD_SIZE] v_a
    prefix_lse,  # [NUM_TOKENS, NUM_HEADS] s_a
    suffix_output,  # [NUM_TOKENS, NUM_HEADS, HEAD_SIZE] v_b
    suffix_lse,  # [NUM_TOKENS, NUM_HEADS] s_b
    HEAD_SIZE: tl.constexpr,
    PADDED_HEAD_SIZE: tl.constexpr,
    OUTPUT_LSE: tl.constexpr,
):
    token_idx = tl.program_id(0)
    head_idx = tl.program_id(1)
    num_heads = tl.num_programs(1)

    p_lse = tl.load(prefix_lse + token_idx * num_heads + head_idx)
    s_lse = tl.load(suffix_lse + token_idx * num_heads + head_idx)
    p_lse = float("-inf") if p_lse == float("inf") else p_lse
    s_lse = float("-inf") if s_lse == float("inf") else s_lse

    max_lse = tl.maximum(p_lse, s_lse)
    p_lse = p_lse - max_lse
    s_lse = s_lse - max_lse
    out_se = tl.exp(p_lse) + tl.exp(s_lse)

    if OUTPUT_LSE:
        out_lse = tl.log(out_se) + max_lse
        tl.store(output_lse + token_idx * num_heads + head_idx, out_lse)

    head_arange = tl.arange(0, PADDED_HEAD_SIZE)
    head_mask = head_arange < HEAD_SIZE
    p_out = tl.load(
        prefix_output
        + token_idx * num_heads * HEAD_SIZE
        + head_idx * HEAD_SIZE
        + head_arange,
        mask=head_mask,
    )
    s_out = tl.load(
        suffix_output
        + token_idx * num_heads * HEAD_SIZE
        + head_idx * HEAD_SIZE
        + head_arange,
        mask=head_mask,
    )

    p_scale = tl.exp(p_lse) / out_se
    s_scale = tl.exp(s_lse) / out_se
    out = p_out * p_scale + s_out * s_scale
    tl.store(
        output + token_idx * num_heads * HEAD_SIZE + head_idx * HEAD_SIZE + head_arange,
        out,
        mask=head_mask,
    )


def merge_state_triton(
    prefix_output: torch.Tensor,
    prefix_lse: torch.Tensor,
    suffix_output: torch.Tensor,
    suffix_lse: torch.Tensor,
    output: Optional[torch.Tensor] = None,
    output_lse: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    # Avoid creating new tensors if they are already provided
    if output is None:
        output = torch.empty_like(prefix_output)
    if output_lse is None:
        output_lse = torch.empty_like(prefix_lse)

    num_tokens = output.shape[0]
    num_query_heads = output.shape[1]
    head_size = output.shape[2]
    padded_head_size = triton.next_power_of_2(head_size)

    merge_state_kernel[(num_tokens, num_query_heads)](
        output,
        output_lse,
        prefix_output,
        prefix_lse,
        suffix_output,
        suffix_lse,
        head_size,
        padded_head_size,
        output_lse is not None,
    )
    return output, output_lse


@triton.jit
def _merge_prefix_stripes_kernel(
    Prefix, PrefixLSE, Chunk, ChunkLSE, Out, TOKENS: tl.constexpr
):
    # One program per token. FA4 emits [batch, heads, tokens] natural-log
    # normalizers and [batch, tokens, heads, dim] values. Every stripe and
    # every causal row has at least one visible key.
    token = tl.program_id(0)
    heads = tl.arange(0, 8)
    offsets = (token * 8 + heads[:, None]) * 128 + tl.arange(0, 128)[None, :]
    index = heads * TOKENS + token
    chunk_lse = tl.load(ChunkLSE + index)
    peak = chunk_lse
    for i in tl.static_range(4):
        peak = tl.maximum(peak, tl.load(PrefixLSE + i * TOKENS * 8 + index))
    denominator = tl.exp(chunk_lse - peak)
    acc = tl.load(Chunk + offsets).to(tl.float32) * denominator[:, None]
    for i in tl.static_range(4):
        weight = tl.exp(tl.load(PrefixLSE + i * TOKENS * 8 + index) - peak)
        denominator += weight
        values = tl.load(Prefix + i * TOKENS * 8 * 128 + offsets)
        acc += values.to(tl.float32) * weight[:, None]
    tl.store(Out + offsets, acc / denominator[:, None])


def merge_prefix_stripes(prefix, prefix_lse, chunk, chunk_lse):
    """Merge four unmasked prefix results and one causal chunk in FP32."""
    tokens = chunk.shape[1]
    assert prefix.shape == (4, tokens, 8, 128)
    assert chunk.shape == (1, tokens, 8, 128)
    assert prefix_lse.shape == (4, 8, tokens)
    assert chunk_lse.shape == (1, 8, tokens)
    assert prefix.dtype == chunk.dtype == torch.bfloat16
    assert prefix_lse.dtype == chunk_lse.dtype == torch.float32
    out = chunk.new_empty((tokens, 8, 128))
    _merge_prefix_stripes_kernel[(tokens,)](
        prefix.contiguous(),
        prefix_lse.contiguous(),
        chunk.contiguous(),
        chunk_lse.contiguous(),
        out,
        tokens,
        num_warps=4,
    )
    return out


def merge_state_mlu(
    prefix_output: torch.Tensor,
    prefix_lse: torch.Tensor,
    suffix_output: torch.Tensor,
    suffix_lse: torch.Tensor,
    output: Optional[torch.Tensor] = None,
    output_lse: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    import torch_mlu_ops

    # Adapt to update_out_and_lse: add a leading batch dimension to output
    # [num_tokens, num_heads, value_head_dim], and transpose LSE from
    # [num_tokens, num_heads] to [1, num_heads, num_tokens].
    lse = prefix_lse.transpose(0, 1).contiguous().unsqueeze(0)
    block_lse = suffix_lse.transpose(0, 1).contiguous().unsqueeze(0)
    if output is None:
        output = torch.empty_like(prefix_output)
    if output_lse is None:
        output_lse = torch.empty_like(lse).squeeze(0).transpose(0, 1)

    result_lse = output_lse.transpose(0, 1).unsqueeze(0)
    copy_lse = not result_lse.is_contiguous()
    if copy_lse:
        result_lse = torch.empty_like(lse)

    _, merged_lse = torch_mlu_ops.update_out_and_lse(
        prefix_output.unsqueeze(0),
        lse,
        suffix_output.unsqueeze(0),
        block_lse,
        result=output.unsqueeze(0),
        result_lse=result_lse,
    )
    if copy_lse:
        output_lse.copy_(merged_lse.squeeze(0).transpose(0, 1))
    return output, output_lse
