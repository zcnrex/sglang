// One warp computes C[64,64] = A[64,K] @ B[64,K]^T. All strides are in
// elements.
extern "C" __global__ void gemm(const unsigned *a, const unsigned *b, float *c,
                                int n, int k) {
  int lane = threadIdx.x % 32, row = lane / 4, col = lane % 4;
  int m0 = 64 * (blockIdx.y * 4 + threadIdx.x / 32), n0 = 64 * blockIdx.x;
  float acc[4][8][4] = {};
#pragma unroll 1
  for (int t = 0; t < k / 2; t += 8) {
    unsigned x[4][4], y[8][2];
#pragma unroll
    for (int i = 0; i < 4; i++) {
#pragma unroll
      for (int j = 0; j < 4; j++)
        x[i][j] = a[(m0 + i * 16 + row + (j % 2) * 8) * (k / 2) + t + col +
                    4 * (j / 2)];
    }
#pragma unroll
    for (int j = 0; j < 8; j++) {
      y[j][0] = b[(n0 + 8 * j + row) * (k / 2) + t + col];
      y[j][1] = b[(n0 + 8 * j + row) * (k / 2) + t + col + 4];
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
#pragma unroll
      for (int j = 0; j < 8; j++) {
        auto &d = acc[i][j];
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(x[i][0]), "r"(x[i][1]), "r"(x[i][2]), "r"(x[i][3]),
                       "r"(y[j][0]), "r"(y[j][1]));
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 4; i++) {
#pragma unroll
    for (int j = 0; j < 8; j++) {
#pragma unroll
      for (int d = 0; d < 4; d++)
        c[(m0 + 16 * i + row + 8 * (d / 2)) * n + n0 + 8 * j + 2 * col +
          d % 2] = acc[i][j][d];
    }
  }
}
