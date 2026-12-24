  // Reuse the shared workspace for the compacted output after all reads.
  static_assert(kThreads == direct16::kStride && kShift == 26);
  auto* words = reinterpret_cast<uint32_t*>(table);
  for (int i = threadIdx.x; i < direct16::kWords; i += kThreads) words[i] = 0;
  __syncthreads();
#pragma unroll 4
  for (int e = threadIdx.x; e < 5 * 2048; e += kThreads) {
    const int token = first_token + e / 2048;
    if (token >= params.tokens) continue;
    const int slot = params.rows[int64_t(token) * params.row_stride + e % 2048];
    if (slot == -1) continue;
    if (uint32_t(slot) > direct16::kMask) __trap();
    const auto h = direct16::bucket(slot);
    atomicOr(&words[direct16::word(h)], direct16::tag(h, e / 2048));
  }
  __syncthreads();
  uint32_t tags[direct16::kWordsPerLane];
  int count = 0;
#pragma unroll
  for (int j = 0; j < direct16::kWordsPerLane; ++j) {
    tags[j] = words[j * kThreads + threadIdx.x];
    count += __popc(direct16::occupied(tags[j]));
  }
  __syncthreads();
  int offset, total;
  Scan(scan_tmp).ExclusiveSum(count, offset, total);
#pragma unroll
  for (int j = 0; j < direct16::kWordsPerLane; ++j) {
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const int v = direct16::unpack(tags[j], threadIdx.x, j, b);
      if (v != -1) table[offset++] = v;
    }
  }
  __syncthreads();
  for (int i = threadIdx.x; i < 10240; i += kThreads) dst[i] = i < total ? table[i] : -1;
  if (threadIdx.x == 0) params.lengths[blockIdx.x] = total;
}
