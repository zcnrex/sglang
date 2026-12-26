/*
 * Copyright (c) 2025 by SGLang team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#pragma once

#include <cstdint>
#include <cstdio>

namespace sglang {
namespace speculative {

typedef enum { FULL_MASK = 0, QLEN_ONLY = 1, QLEN_ONLY_BITPACKING = 2 } TreeMaskMode;

namespace {

static constexpr int kBuildTreeMapCap = 2048;

__device__ __forceinline__ int build_tree_map_lookup(
    const int64_t* __restrict__ map_keys,
    const int16_t* __restrict__ map_vals,
    int cap_mask,
    int64_t key,
    int not_found) {
  if (key == -1) {
    return not_found;
  }
  uint32_t slot = static_cast<uint32_t>((static_cast<uint64_t>(key) * 0x9e3779b97f4a7c15ULL) >> 32) & cap_mask;
  while (true) {
    int64_t k = map_keys[slot];
    if (k == -1) {
      return not_found;
    }
    if (k == key) {
      return static_cast<int>(map_vals[slot]);
    }
    slot = (slot + 1) & cap_mask;
  }
}

}  // namespace

// parent_list [bs, topk * (depth - 1) + 1)]
// selected_index [bs, draft_token_num - 1]
// verified_seq_len [bs]
// tree_mask [draft_token*(seq_len[0]+draft_token) | draft_token*(seq_len[1]+draft_token) | ..] =
// [sum(verified_seq_len)*draft_token+bs*draft_token*draft_token] positions [bs * draft_token] retrive_index [b,
// draft_token] retrive_next_token [b, draft_token] retrive_next_sibling [b, draft_token]
template <int kMapCap>
__global__ void build_tree_efficient_impl(
    int64_t* parent_list,
    int64_t* selected_index,
    int64_t* verified_seq_len,
    bool* tree_mask,
    int64_t* positions,
    int64_t* retrive_index,
    int64_t* retrive_next_token,
    int64_t* retrive_next_sibling,
    int topk,
    int depth,
    int draft_token_num,
    int tree_mask_mode) {
  __shared__ int64_t map_keys[kMapCap];
  __shared__ int16_t map_vals[kMapCap];

  int bid = blockIdx.x;
  int tid = threadIdx.x;

  int const num_sel = draft_token_num - 1;
  int cap = 16;
  while (cap < 2 * num_sel && cap < kMapCap) {
    cap <<= 1;
  }
  int const cap_mask = cap - 1;
  for (int s = tid; s < cap; s += blockDim.x) {
    map_keys[s] = -1;
  }
  __syncthreads();
  if (tid < num_sel) {
    int64_t const key = selected_index[bid * num_sel + tid];
    if (key != -1) {
      uint32_t slot = static_cast<uint32_t>((static_cast<uint64_t>(key) * 0x9e3779b97f4a7c15ULL) >> 32) & cap_mask;
      unsigned long long const empty = static_cast<unsigned long long>(-1);
      while (atomicCAS(
                 reinterpret_cast<unsigned long long*>(&map_keys[slot]), empty, static_cast<unsigned long long>(key)) !=
             empty) {
        slot = (slot + 1) & cap_mask;
      }
      map_vals[slot] = static_cast<int16_t>(tid);
    }
  }
  __syncthreads();

  if (tid >= draft_token_num) {
    return;
  }
  int seq_tree_idx = draft_token_num * draft_token_num * bid;
  for (int i = 0; i < bid; i++) {
    seq_tree_idx += verified_seq_len[i] * draft_token_num;
  }
  int seq_len = verified_seq_len[bid];
  int token_tree_idx;
  if (tree_mask_mode == FULL_MASK) {
    token_tree_idx = seq_tree_idx + (seq_len + draft_token_num) * tid + seq_len + 1;
  } else {
    token_tree_idx = draft_token_num * draft_token_num * bid + draft_token_num * tid + 1;
  }
  tree_mask[token_tree_idx - 1] = true;
  for (int i = 0; i < draft_token_num - 1; i++) {
    tree_mask[token_tree_idx + i] = false;
  }

  int position = 0;
  if (tid == 0) {
    positions[bid * draft_token_num] = seq_len;

    int retrive_index_offset = bid * draft_token_num;
    for (int i = draft_token_num - 1; i > 0; --i) {
      int current_token_idx = retrive_index_offset + i;
      retrive_index[bid * draft_token_num + i] = current_token_idx;
      int parent_tb_idx = selected_index[bid * num_sel + i - 1] / topk;
      int parent_position = 0;
      if (parent_tb_idx > 0) {
        int64_t parent_token_idx = parent_list[bid * (topk * (depth - 1) + 1) + parent_tb_idx];
        parent_position = build_tree_map_lookup(map_keys, map_vals, cap_mask, parent_token_idx, draft_token_num);
        if (parent_position < draft_token_num) {
          ++parent_position;
        }
      }
      if (parent_position == draft_token_num) {
        printf(
            "WARNING: invalid eagle tree!!! Detected a token with no parent token selected. "
            "Please check if the logprob has nan. The token will be ignored to keep proceeding.\n");
        continue;
      }

      if (retrive_next_token[bid * draft_token_num + parent_position] == -1) {
        retrive_next_token[bid * draft_token_num + parent_position] = i;
      } else {
        int origin_next_token = retrive_next_token[bid * draft_token_num + parent_position];
        retrive_next_token[bid * draft_token_num + parent_position] = i;
        retrive_next_sibling[bid * draft_token_num + i] = origin_next_token;
      }
    }
    retrive_index[bid * draft_token_num] = bid * draft_token_num;
  } else {
    int cur_position = tid - 1;
    while (true) {
      position += 1;
      tree_mask[token_tree_idx + cur_position] = true;
      int parent_tb_idx = selected_index[bid * num_sel + cur_position] / topk;
      if (parent_tb_idx == 0) {
        break;
      }

      int64_t token_idx = parent_list[bid * (topk * (depth - 1) + 1) + parent_tb_idx];
      cur_position = build_tree_map_lookup(map_keys, map_vals, cap_mask, token_idx, draft_token_num);
      if (cur_position >= draft_token_num) {
        break;
      }
    }
    positions[bid * draft_token_num + tid] = position + seq_len;
  }
}

__global__ void build_tree_efficient(
    int64_t* parent_list,
    int64_t* selected_index,
    int64_t* verified_seq_len,
    bool* tree_mask,
    int64_t* positions,
    int64_t* retrive_index,
    int64_t* retrive_next_token,
    int64_t* retrive_next_sibling,
    int topk,
    int depth,
    int draft_token_num,
    int tree_mask_mode) {
  __shared__ int64_t map_keys[kBuildTreeMapCap];
  __shared__ int16_t map_vals[kBuildTreeMapCap];

  int bid = blockIdx.x;
  int tid = threadIdx.x;

  int const num_sel = draft_token_num - 1;
  int cap = 16;
  while (cap < 2 * num_sel && cap < kBuildTreeMapCap) {
    cap <<= 1;
  }
  int const cap_mask = cap - 1;
  for (int s = tid; s < cap; s += blockDim.x) {
    map_keys[s] = -1;
  }
  __syncthreads();
  if (tid < num_sel) {
    int64_t const key = selected_index[bid * num_sel + tid];
    if (key != -1) {
      uint32_t slot = static_cast<uint32_t>((static_cast<uint64_t>(key) * 0x9e3779b97f4a7c15ULL) >> 32) & cap_mask;
      unsigned long long const empty = static_cast<unsigned long long>(-1);
      while (atomicCAS(
                 reinterpret_cast<unsigned long long*>(&map_keys[slot]), empty, static_cast<unsigned long long>(key)) !=
             empty) {
        slot = (slot + 1) & cap_mask;
      }
      map_vals[slot] = static_cast<int16_t>(tid);
    }
  }
  __syncthreads();

  if (tid >= draft_token_num) {
    return;
  }
  int seq_tree_idx = draft_token_num * draft_token_num * bid;
  for (int i = 0; i < bid; i++) {
    seq_tree_idx += verified_seq_len[i] * draft_token_num;
  }
  int seq_len = verified_seq_len[bid];
  int token_tree_idx;
  if (tree_mask_mode == FULL_MASK) {
    token_tree_idx = seq_tree_idx + (seq_len + draft_token_num) * tid + seq_len + 1;
  } else {
    token_tree_idx = draft_token_num * draft_token_num * bid + draft_token_num * tid + 1;
  }
  tree_mask[token_tree_idx - 1] = true;
  for (int i = 0; i < draft_token_num - 1; i++) {
    tree_mask[token_tree_idx + i] = false;
  }

  int position = 0;
  if (tid == 0) {
    positions[bid * draft_token_num] = seq_len;

    int retrive_index_offset = bid * draft_token_num;
    for (int i = draft_token_num - 1; i > 0; --i) {
      int current_token_idx = retrive_index_offset + i;
      retrive_index[bid * draft_token_num + i] = current_token_idx;
      int parent_tb_idx = selected_index[bid * num_sel + i - 1] / topk;
      int parent_position = 0;
      if (parent_tb_idx > 0) {
        int64_t parent_token_idx = parent_list[bid * (topk * (depth - 1) + 1) + parent_tb_idx];
        parent_position = build_tree_map_lookup(map_keys, map_vals, cap_mask, parent_token_idx, draft_token_num);
        if (parent_position < draft_token_num) {
          ++parent_position;
        }
      }
      if (parent_position == draft_token_num) {
        printf(
            "WARNING: invalid eagle tree!!! Detected a token with no parent token selected. "
            "Please check if the logprob has nan. The token will be ignored to keep proceeding.\n");
        continue;
      }

      if (retrive_next_token[bid * draft_token_num + parent_position] == -1) {
        retrive_next_token[bid * draft_token_num + parent_position] = i;
      } else {
        int origin_next_token = retrive_next_token[bid * draft_token_num + parent_position];
        retrive_next_token[bid * draft_token_num + parent_position] = i;
        retrive_next_sibling[bid * draft_token_num + i] = origin_next_token;
      }
    }
    retrive_index[bid * draft_token_num] = bid * draft_token_num;
  } else {
    int cur_position = tid - 1;
    while (true) {
      position += 1;
      tree_mask[token_tree_idx + cur_position] = true;
      int parent_tb_idx = selected_index[bid * num_sel + cur_position] / topk;
      if (parent_tb_idx == 0) {
        break;
      }

      int64_t token_idx = parent_list[bid * (topk * (depth - 1) + 1) + parent_tb_idx];
      cur_position = build_tree_map_lookup(map_keys, map_vals, cap_mask, token_idx, draft_token_num);
      if (cur_position >= draft_token_num) {
        break;
      }
    }
    positions[bid * draft_token_num + tid] = position + seq_len;
  }
}

// parent_list [bs, topk * (depth - 1) + 1)]
// selected_index [bs, draft_token_num - 1]
// verified_seq_len [bs]
// tree_mask: [draft_token*num_bytes_per_item | .. ] = [bs*draft_token*num_bytes_per_item]
// positions [bs * draft_token]
// retrive_index [bs, draft_token]
// retrive_next_token [bs, draft_token]
// retrive_next_sibling [bs, draft_token]
template <int kMapCap>
__global__ void build_tree_efficient_partial_packed_impl(
    int64_t* parent_list,
    int64_t* selected_index,
    int64_t* verified_seq_len,
    uint8_t* tree_mask,
    int64_t* positions,
    int64_t* retrive_index,
    int64_t* retrive_next_token,
    int64_t* retrive_next_sibling,
    int topk,
    int depth,
    int draft_token_num,
    size_t num_bytes_per_item) {
  __shared__ int64_t map_keys[kMapCap];
  __shared__ int16_t map_vals[kMapCap];

  int bid = blockIdx.x;
  int tid = threadIdx.x;

  int const num_sel = draft_token_num - 1;
  int cap = 16;
  while (cap < 2 * num_sel && cap < kMapCap) {
    cap <<= 1;
  }
  int const cap_mask = cap - 1;
  for (int s = tid; s < cap; s += blockDim.x) {
    map_keys[s] = -1;
  }
  __syncthreads();
  if (tid < num_sel) {
    int64_t const key = selected_index[bid * num_sel + tid];
    if (key != -1) {
      uint32_t slot = static_cast<uint32_t>((static_cast<uint64_t>(key) * 0x9e3779b97f4a7c15ULL) >> 32) & cap_mask;
      unsigned long long const empty = static_cast<unsigned long long>(-1);
      while (atomicCAS(
                 reinterpret_cast<unsigned long long*>(&map_keys[slot]), empty, static_cast<unsigned long long>(key)) !=
             empty) {
        slot = (slot + 1) & cap_mask;
      }
      map_vals[slot] = static_cast<int16_t>(tid);
    }
  }
  __syncthreads();

  if (tid >= draft_token_num) {
    return;
  }
  int seq_len = verified_seq_len[bid];
  int token_tree_idx = (bid * draft_token_num + tid) * num_bytes_per_item;
  uint32_t mask_bits = 1u;  // little endian, bit 0 is always root

  int position = 0;
  if (tid == 0) {
    positions[bid * draft_token_num] = seq_len;

    int retrive_index_offset = bid * draft_token_num;
    for (int i = draft_token_num - 1; i > 0; --i) {
      int current_token_idx = retrive_index_offset + i;
      retrive_index[bid * draft_token_num + i] = current_token_idx;
      int parent_tb_idx = selected_index[bid * num_sel + i - 1] / topk;
      int parent_position = 0;
      if (parent_tb_idx > 0) {
        int64_t parent_token_idx = parent_list[bid * (topk * (depth - 1) + 1) + parent_tb_idx];
        parent_position = build_tree_map_lookup(map_keys, map_vals, cap_mask, parent_token_idx, draft_token_num);
        if (parent_position < draft_token_num) {
          ++parent_position;
        }
      }
      if (parent_position == draft_token_num) {
        printf(
            "WARNING: invalid eagle tree!!! Detected a token with no parent token selected. "
            "Please check if the logprob has nan. The token will be ignored to keep proceeding.\n");
        continue;
      }

      if (retrive_next_token[bid * draft_token_num + parent_position] == -1) {
        retrive_next_token[bid * draft_token_num + parent_position] = i;
      } else {
        int origin_next_token = retrive_next_token[bid * draft_token_num + parent_position];
        retrive_next_token[bid * draft_token_num + parent_position] = i;
        retrive_next_sibling[bid * draft_token_num + i] = origin_next_token;
      }
    }
    retrive_index[bid * draft_token_num] = bid * draft_token_num;
  } else {
    int cur_position = tid - 1;
    while (true) {
      position += 1;
      mask_bits |= (1u << (cur_position + 1));
      int parent_tb_idx = selected_index[bid * num_sel + cur_position] / topk;
      if (parent_tb_idx == 0) {
        break;
      }

      int64_t token_idx = parent_list[bid * (topk * (depth - 1) + 1) + parent_tb_idx];
      cur_position = build_tree_map_lookup(map_keys, map_vals, cap_mask, token_idx, draft_token_num);
      if (cur_position >= draft_token_num) {
        break;
      }
    }
    positions[bid * draft_token_num + tid] = position + seq_len;
  }

  for (size_t b = 0; b < num_bytes_per_item; ++b) {
    tree_mask[token_tree_idx + b] = static_cast<uint8_t>((mask_bits >> (8u * b)) & 0xFFu);
  }
}

__global__ void build_tree_efficient_partial_packed(
    int64_t* parent_list,
    int64_t* selected_index,
    int64_t* verified_seq_len,
    uint8_t* tree_mask,
    int64_t* positions,
    int64_t* retrive_index,
    int64_t* retrive_next_token,
    int64_t* retrive_next_sibling,
    int topk,
    int depth,
    int draft_token_num,
    size_t num_bytes_per_item) {
  __shared__ int64_t map_keys[kBuildTreeMapCap];
  __shared__ int16_t map_vals[kBuildTreeMapCap];

  int bid = blockIdx.x;
  int tid = threadIdx.x;

  int const num_sel = draft_token_num - 1;
  int cap = 16;
  while (cap < 2 * num_sel && cap < kBuildTreeMapCap) {
    cap <<= 1;
  }
  int const cap_mask = cap - 1;
  for (int s = tid; s < cap; s += blockDim.x) {
    map_keys[s] = -1;
  }
  __syncthreads();
  if (tid < num_sel) {
    int64_t const key = selected_index[bid * num_sel + tid];
    if (key != -1) {
      uint32_t slot = static_cast<uint32_t>((static_cast<uint64_t>(key) * 0x9e3779b97f4a7c15ULL) >> 32) & cap_mask;
      unsigned long long const empty = static_cast<unsigned long long>(-1);
      while (atomicCAS(
                 reinterpret_cast<unsigned long long*>(&map_keys[slot]), empty, static_cast<unsigned long long>(key)) !=
             empty) {
        slot = (slot + 1) & cap_mask;
      }
      map_vals[slot] = static_cast<int16_t>(tid);
    }
  }
  __syncthreads();

  if (tid >= draft_token_num) {
    return;
  }
  int seq_len = verified_seq_len[bid];
  int token_tree_idx = (bid * draft_token_num + tid) * num_bytes_per_item;
  uint32_t mask_bits = 1u;

  int position = 0;
  if (tid == 0) {
    positions[bid * draft_token_num] = seq_len;
    int retrive_index_offset = bid * draft_token_num;
    for (int i = draft_token_num - 1; i > 0; --i) {
      int current_token_idx = retrive_index_offset + i;
      retrive_index[bid * draft_token_num + i] = current_token_idx;
      int parent_tb_idx = selected_index[bid * num_sel + i - 1] / topk;
      int parent_position = 0;
      if (parent_tb_idx > 0) {
        int64_t parent_token_idx = parent_list[bid * (topk * (depth - 1) + 1) + parent_tb_idx];
        parent_position = build_tree_map_lookup(map_keys, map_vals, cap_mask, parent_token_idx, draft_token_num);
        if (parent_position < draft_token_num) {
          ++parent_position;
        }
      }
      if (parent_position == draft_token_num) {
        printf(
            "WARNING: invalid eagle tree!!! Detected a token with no parent token selected. "
            "Please check if the logprob has nan. The token will be ignored to keep proceeding.\n");
        continue;
      }
      if (retrive_next_token[bid * draft_token_num + parent_position] == -1) {
        retrive_next_token[bid * draft_token_num + parent_position] = i;
      } else {
        int origin_next_token = retrive_next_token[bid * draft_token_num + parent_position];
        retrive_next_token[bid * draft_token_num + parent_position] = i;
        retrive_next_sibling[bid * draft_token_num + i] = origin_next_token;
      }
    }
    retrive_index[bid * draft_token_num] = bid * draft_token_num;
  } else {
    int cur_position = tid - 1;
    while (true) {
      position += 1;
      mask_bits |= (1u << (cur_position + 1));
      int parent_tb_idx = selected_index[bid * num_sel + cur_position] / topk;
      if (parent_tb_idx == 0) {
        break;
      }
      int64_t token_idx = parent_list[bid * (topk * (depth - 1) + 1) + parent_tb_idx];
      cur_position = build_tree_map_lookup(map_keys, map_vals, cap_mask, token_idx, draft_token_num);
      if (cur_position >= draft_token_num) {
        break;
      }
    }
    positions[bid * draft_token_num + tid] = position + seq_len;
  }

  for (size_t b = 0; b < num_bytes_per_item; ++b) {
    tree_mask[token_tree_idx + b] = static_cast<uint8_t>((mask_bits >> (8u * b)) & 0xFFu);
  }
}

template <typename IdType, typename IdType2>
__global__ void VerifyTreeGreedyWarp(
    IdType* predicts,
    IdType* accept_index,
    IdType* accept_token_num,  // mutable
    IdType2* candidates,
    IdType2* retrive_index,
    IdType2* retrive_next_token,
    IdType2* retrive_next_sibling,
    IdType2* target_predict,
    uint32_t batch_size,
    uint32_t num_speculative_tokens,
    uint32_t num_draft_tokens) {
  uint32_t bx = blockIdx.x;
  uint32_t tid = threadIdx.x;
  uint32_t base = bx * num_draft_tokens;
  bool valid = tid < num_draft_tokens;

  // Stage the entire <=32-node tree into warp registers once (coalesced loads).
  IdType2 my_ret = valid ? retrive_index[base + tid] : 0;
  IdType2 my_cand = valid ? candidates[base + tid] : 0;
  IdType2 my_next = valid ? retrive_next_token[base + tid] : -1;
  IdType2 my_sib = valid ? retrive_next_sibling[base + tid] : -1;
  IdType2 my_tgt = valid ? target_predict[my_ret] : 0;

  constexpr unsigned kFullMask = 0xffffffffu;
  IdType2 last_accepted_retrive_idx = __shfl_sync(kFullMask, my_ret, 0);
  IdType2 target_token_id = __shfl_sync(kFullMask, my_tgt, 0);
  if (tid == 0) {
    accept_index[bx * num_speculative_tokens] = last_accepted_retrive_idx;
  }
  uint32_t num_accepted_tokens = 0;
  int cur_index = 0;

  for (uint32_t j = 1; j < num_speculative_tokens; ++j) {
    cur_index = static_cast<int>(__shfl_sync(kFullMask, my_next, cur_index));
    while (cur_index != -1) {
      IdType2 draft_index = __shfl_sync(kFullMask, my_ret, cur_index);
      IdType2 draft_token_id = __shfl_sync(kFullMask, my_cand, cur_index);
      if (draft_token_id == target_token_id) {
        if (tid == 0) {
          predicts[last_accepted_retrive_idx] = target_token_id;
          accept_index[bx * num_speculative_tokens + num_accepted_tokens + 1] = draft_index;
        }
        ++num_accepted_tokens;
        last_accepted_retrive_idx = draft_index;
        target_token_id = __shfl_sync(kFullMask, my_tgt, cur_index);
        break;
      }
      cur_index = static_cast<int>(__shfl_sync(kFullMask, my_sib, cur_index));
    }
    if (cur_index == -1) break;
  }
  if (tid == 0) {
    accept_token_num[bx] = num_accepted_tokens;
    predicts[last_accepted_retrive_idx] = target_token_id;
  }
}
template <typename IdType, typename IdType2>
__global__ void VerifyTreeGreedy(
    IdType* predicts,
    IdType* accept_index,
    IdType* accept_token_num,  // mutable
    IdType2* candidates,
    IdType2* retrive_index,
    IdType2* retrive_next_token,
    IdType2* retrive_next_sibling,
    IdType2* target_predict,
    uint32_t batch_size,
    uint32_t num_speculative_tokens,
    uint32_t num_draft_tokens) {
  uint32_t bx = blockIdx.x;

  IdType2 last_accepted_retrive_idx = retrive_index[bx * num_draft_tokens];
  accept_index[bx * num_speculative_tokens] = last_accepted_retrive_idx;
  uint32_t num_accepted_tokens = 0;
  IdType2 cur_index = 0;

  for (uint32_t j = 1; j < num_speculative_tokens; ++j) {
    cur_index = retrive_next_token[bx * num_draft_tokens + cur_index];
    while (cur_index != -1) {
      IdType2 draft_index = retrive_index[bx * num_draft_tokens + cur_index];
      IdType2 draft_token_id = candidates[bx * num_draft_tokens + cur_index];
      IdType2 target_token_id = target_predict[last_accepted_retrive_idx];

      if (draft_token_id == target_token_id) {
        // accept token
        predicts[last_accepted_retrive_idx] = target_token_id;
        ++num_accepted_tokens;
        accept_index[bx * num_speculative_tokens + num_accepted_tokens] = draft_index;
        last_accepted_retrive_idx = draft_index;
        break;
      } else {
        cur_index = retrive_next_sibling[bx * num_draft_tokens + cur_index];
      }
    }
    if (cur_index == -1) break;
  }
  accept_token_num[bx] = num_accepted_tokens;
  predicts[last_accepted_retrive_idx] = target_predict[last_accepted_retrive_idx];
}

}  // namespace speculative
}  // namespace sglang
