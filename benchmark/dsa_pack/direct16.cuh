// Benchmark-only V32 pack for a gathered cache of at most 16384 slots.
// Stock walks the 14-bit buckets in lane-major order. Its odd multiplier
// permutes this domain. Only the five query tags need shared storage.
namespace direct16 {
constexpr uint32_t kMask = 16383;
constexpr uint32_t kInverse = 12113;
static_assert(((2654435761u * kInverse) & kMask) == 1u);
constexpr int kWords = 4096;
constexpr int kStride = 256;
constexpr int kWordsPerLane = kWords / kStride;

__device__ inline uint32_t bucket(uint32_t slot) {
  return (slot * 2654435761u) & kMask;
}

__device__ inline uint32_t word(uint32_t h) {
  return (h >> 10) * kStride + (h & 255u);
}

__device__ inline uint32_t tag(uint32_t h, int query) {
  return 1u << (8 * ((h >> 8) & 3) + query);
}

__device__ inline uint32_t occupied(uint32_t x) {
  // Bytes hold at most 31, so additions cannot carry across bytes.
  return (x + 0x7f7f7f7fu) & 0x80808080u;
}

__device__ inline int32_t unpack(uint32_t x, int lane, int j, int byte) {
  const uint32_t h = lane + (4 * j + byte) * kStride;
  const uint32_t owners = (x >> (byte * 8)) & 31;
  return owners ? int32_t(((h * kInverse) & kMask) | (owners << 26)) : -1;
}
}  // namespace direct16
