// CPU-only replay of the inserted block body with C++20 synchronization.
// No CUDA semantics, resource limit or timing conclusions follow from this.
#include <array>
#include <atomic>
#include <barrier>
#include <bit>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <thread>
#include <vector>
#include <algorithm>

#define __device__
#include "direct16.cuh"
#undef __device__

constexpr int kThreads = 256, kShift = 26, kWidth = 10240;
constexpr int kStride = 2112;
struct Index { int x; };
static thread_local Index threadIdx;
constexpr Index blockIdx{1};
static std::barrier barrier(kThreads);
static int32_t table[kWidth];
static std::array<int, kThreads> counts;
static void __syncthreads() { barrier.arrive_and_wait(); }
static void atomicOr(uint32_t* p, uint32_t mask) {
  std::atomic_ref<uint32_t>(*p).fetch_or(mask, std::memory_order_relaxed);
}
static int __popc(uint32_t x) { return std::popcount(x); }
[[noreturn]] static void __trap() { std::abort(); }
struct Scan {
  Scan(int) {}
  void ExclusiveSum(int n, int& offset, int& total) const {
    counts[threadIdx.x] = n;
    __syncthreads();
    offset = std::accumulate(counts.begin(), counts.begin() + threadIdx.x, 0);
    total = std::accumulate(counts.begin(), counts.end(), 0);
  }
};
struct Params {
  int tokens;
  int row_stride;
  const int32_t* rows;
  int32_t* lengths;
};

void run(Params params, int32_t* dst) {
  constexpr int first_token = blockIdx.x * 5, scan_tmp = 0;
#include "direct16_body.cuh"

int main() {
  std::mt19937 rng(51);
  std::vector<int> slots(16384);
  std::iota(slots.begin(), slots.end(), 0);
  for (int trial = 0; trial < 10; ++trial) {
    int n = 1 + trial % 5;
    std::vector<int> rows((5 + n) * kStride, -1);
    std::vector<int> ref(16384, -1);
    for (int q = 0; q < n; ++q) {
      if (trial > 4) std::shuffle(slots.begin(), slots.end(), rng);
      int length = trial == 0 ? 0 : trial == 4 ? 2048 : int(rng() % 2049);
      for (int i = 0; i < length; ++i) {
        int slot = slots[i + (trial == 4 ? 2048*q : 0)];
        rows[(q+5)*kStride+i] = slot;
        auto& entry = ref[(uint32_t(slot) * 2654435761u) & 16383];
        if (entry == -1) entry = slot;
        entry |= 1 << (q + 26);
      }
    }
    std::vector<int> expected;
    for (int t = 0; t < kThreads; ++t)
      for (int j = t; j < 16384; j += kThreads)
        if (ref[j] != -1) expected.push_back(ref[j]);
    std::vector<int> dst(kWidth, -3);
    int lengths[2] = {-5, -5};
    Params p{5+n, kStride, rows.data(), lengths};
    std::vector<std::thread> threads;
    for (int i = 0; i < kThreads; ++i)
      threads.emplace_back([&,i] { threadIdx.x = i; run(p, dst.data()); });
    for (auto& t : threads) t.join();
    assert(lengths[0] == -5 && lengths[1] == int(expected.size()));
    expected.resize(kWidth, -1);
    assert(expected == dst);
  }
  std::cout << "10 cooperative CPU groups passed, including full and empty unions\n";
}
