// Exercise the CUDA helpers on host against the upstream bucket scan.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

#define __device__
#include "direct16.cuh"
#undef __device__

int main() {
  std::mt19937 rng(391);
  std::vector<int> slots(16384);
  std::iota(slots.begin(), slots.end(), 0);
  for (int s : slots) {
    auto h = direct16::bucket(s);
    for (unsigned owner = 1; owner <= 31; ++owner) {
      uint32_t x = 0;
      for (int q = 0; q < 5; ++q) if (owner & (1 << q)) x |= direct16::tag(h, q);
      assert(direct16::unpack(x, h % 256, h / 1024, h / 256 % 4) == (s | int(owner << 26)));
    }
  }
  for (int trial = 0; trial < 160; ++trial) {
    std::array<int, 16384> ref;
    ref.fill(-1);
    std::array<uint32_t, direct16::kWords> buf{};
    for (int q = 0; q < trial % 6; ++q) {
      if (q == 0 || trial % 3 == 1) std::shuffle(slots.begin(), slots.end(), rng);
      const int count = trial % 4 ? 2048 : int(rng() % 2049);
      for (int i = 0; i < count; ++i) {
        const int s = slots[i + (trial % 3 == 2 ? 2048 * q : 0)];
        const int h = (s * 2654435761u) & 16383;
        if (ref[h] == -1) ref[h] = s;
        ref[h] |= 1 << (26 + q);
        buf[direct16::word(h)] |= direct16::tag(h, q);
      }
    }
    std::vector<int> expected, packed;
    int total = 0;
    for (int t = 0; t < 256; ++t) {
      for (int j = t; j < 16384; j += 256) if (ref[j] != -1) expected.push_back(ref[j]);
      for (int j = 0; j < direct16::kWordsPerLane; ++j) {
        auto x = buf[t + j * 256];
        total += __builtin_popcount(direct16::occupied(x));
        for (int b = 0; b < 4; ++b) {
          int v = direct16::unpack(x, t, j, b);
          if (v != -1) packed.push_back(v);
        }
      }
    }
    assert(total == int(expected.size()) && packed == expected);
  }
  std::cout << "507904 slot/mask combinations and 160 grouped scans passed\n";
}
