// One 128-thread CTA computes C[2*WM, 2*WN] = A @ B^T.
// M, N and K must be multiples of 2*WM, 2*WN and 32 respectively.
#ifndef WM
#define WM 32
#endif
#ifndef WN
#define WN 32
#endif
#ifndef STAGES
#define STAGES 2
#endif
#ifndef XOR_MASK
#define XOR_MASK 7
#endif

static_assert(WM == 32 || WM == 64);
static_assert(WN == 32 || WN == 64);
static_assert(STAGES == 1 || STAGES == 2);
static_assert(XOR_MASK >= 0 && XOR_MASK <= 7);

namespace {
constexpr int kRowsA = 2 * WM;
constexpr int kRowsB = 2 * WN;
constexpr int kStageBytes = (kRowsA + kRowsB) * 64;

// Each pair of rows contains eight 16-byte vectors. Both rows use the
// same XOR, so the permutation stays inside the pair even when bit 2 flips.
__device__ __forceinline__ unsigned offset(int row, int col) {
  return 16 * ((4 * row + col / 8) ^ ((row >> 1) & XOR_MASK));
}

template <int Rows>
__device__ __forceinline__ void copy_rows(unsigned smem, const unsigned *src,
                                          int stride) {
#pragma unroll
  for (int base = 0; base < Rows * 4; base += 128) {
    int v = base + threadIdx.x;
    int row = v / 4, col = 8 * (v % 4);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :
                 : "r"(smem + offset(row, col)),
                   "l"(src + row * stride + col / 2)
                 : "memory");
  }
}

__device__ __forceinline__ void stage(unsigned smem, const unsigned *a,
                                      const unsigned *b, int stride) {
  copy_rows<kRowsA>(smem, a, stride);
  copy_rows<kRowsB>(smem + kRowsA * 64, b, stride);
  asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void load_four(unsigned addr, unsigned *r) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr)
               : "memory");
}
} // namespace

extern "C" __global__ void gemm(const unsigned *a, const unsigned *b, float *c,
                                int n, int k) {
  __shared__ __align__(128) unsigned smem[STAGES * kStageBytes / 4];
  unsigned base = static_cast<unsigned>(__cvta_generic_to_shared(smem));
  int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  int wm = (warp / 2) * WM, wn = (warp % 2) * WN;
  int m0 = blockIdx.y * kRowsA, n0 = blockIdx.x * kRowsB;
  a += m0 * (k / 2);
  b += n0 * (k / 2);
  float acc[WM / 16][WN / 8][4] = {};
#if STAGES == 2
  stage(base, a, b, k / 2);
#endif
#pragma unroll 1
  for (int t = 0; t < k; t += 32) {
    unsigned current = base + ((t / 32) % STAGES) * kStageBytes;
#if STAGES == 1
    stage(current, a + t / 2, b + t / 2, k / 2);
#endif
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    // Publish this tile and retire every warp's reads of the previous tile
    // before issuing the next copy into the recycled buffer.
    __syncthreads();
#if STAGES == 2
    if (t + 32 < k) {
      unsigned next = base + (1 - (t / 32) % 2) * kStageBytes;
      stage(next, a + t / 2 + 16, b + t / 2 + 16, k / 2);
    }
#endif
#pragma unroll
    for (int sub = 0; sub < 32; sub += 16) {
      unsigned x[WM / 16][4], y[WN / 16][4];
#pragma unroll
      for (int i = 0; i < WM / 16; i++)
        load_four(current +
                      offset(wm + 16 * i + lane % 16, sub + 8 * (lane / 16)),
                  x[i]);
#pragma unroll
      for (int j = 0; j < WN / 16; j++)
        load_four(current + kRowsA * 64 +
                      offset(wn + 16 * j + lane % 8 + 8 * (lane / 16),
                             sub + 8 * ((lane / 8) % 2)),
                  y[j]);
#pragma unroll
      for (int i = 0; i < WM / 16; i++) {
#pragma unroll
        for (int j = 0; j < WN / 8; j++) {
          auto &d = acc[i][j];
          auto *r = &y[j / 2][2 * (j % 2)];
          asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                       "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                       : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                       : "r"(x[i][0]), "r"(x[i][1]), "r"(x[i][2]), "r"(x[i][3]),
                         "r"(r[0]), "r"(r[1]));
        }
      }
    }
#if STAGES == 1
    __syncthreads();
#endif
  }
#pragma unroll
  for (int i = 0; i < WM / 16; i++) {
#pragma unroll
    for (int j = 0; j < WN / 8; j++) {
#pragma unroll
      for (int d = 0; d < 4; d++)
        c[(m0 + wm + 16 * i + lane / 4 + 8 * (d / 2)) * n + n0 + wn + 8 * j +
          2 * (lane % 4) + d % 2] = acc[i][j][d];
    }
  }
}
