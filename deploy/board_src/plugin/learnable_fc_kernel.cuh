#ifndef SP_LEARNABLE_FC_KERNEL_CUH_
#define SP_LEARNABLE_FC_KERNEL_CUH_

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace sp {
namespace kps {

#ifndef SP_KPS_MTILE
#define SP_KPS_MTILE 16
#endif
#ifndef SP_KPS_THREADS
#define SP_KPS_THREADS 256
#endif
constexpr int kMTile = SP_KPS_MTILE;
constexpr int kThreads = SP_KPS_THREADS;
constexpr int kNPad = 32;
constexpr int kK = 256;
constexpr int kN = 18;

// FP16 inputs/weights/bias/output with FP32 accumulation. One CTA owns 32
// anchors; the 9KB weight is staged once per CTA and reused across all rows.
__global__ __launch_bounds__(kThreads) void learnable_fc_kernel(
    const half* a, const half* w, const half* bias, half* out, int m) {
  __shared__ half as[kMTile][kK];
  __shared__ half bs[kK][kNPad];
  const int tid = threadIdx.x;

  const int row_base = blockIdx.x * kMTile;
  for (int idx = tid; idx < kMTile * kK; idx += blockDim.x) {
    const int r = idx / kK;
    const int k = idx - r * kK;
    const int gr = row_base + r;
    as[r][k] = (gr < m) ? a[gr * kK + k] : __float2half(0.0f);
  }
  for (int idx = tid; idx < kK * kNPad; idx += blockDim.x) {
    const int k = idx / kNPad;
    const int c = idx - k * kNPad;
    bs[k][c] = (c < kN) ? w[k * kN + c] : __float2half(0.0f);
  }
  __syncthreads();

  const int row0 = tid / kNPad;
  const int col = tid - row0 * kNPad;
  const float b = (col < kN) ? __half2float(bias[col]) : 0.0f;
  for (int r = row0; r < kMTile; r += blockDim.x / kNPad) {
    const int gr = row_base + r;
    if (gr >= m || col >= kN) continue;
    float acc = 0.0f;
    for (int k = 0; k < kK; ++k) {
      acc = fmaf(__half2float(as[r][k]), __half2float(bs[k][col]), acc);
    }
    // Match the exported FP16 MatMul -> FP16 Add boundary.
    const half mm = __float2half_rn(acc);
    out[gr * kN + col] = __float2half_rn(__half2float(mm) + b);
  }
};

inline void launch_learnable_fc(const half* a, const half* w, const half* bias,
                                half* out, int m, cudaStream_t stream) {
  const int blocks = (m + kMTile - 1) / kMTile;
  learnable_fc_kernel<<<blocks, kThreads, 0, stream>>>(a, w, bias, out, m);
}

}  // namespace kps
}  // namespace sp

#endif  // SP_LEARNABLE_FC_KERNEL_CUH_
