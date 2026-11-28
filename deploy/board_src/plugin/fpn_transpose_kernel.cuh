#ifndef SP_FPN_TRANSPOSE_KERNEL_CUH_
#define SP_FPN_TRANSPOSE_KERNEL_CUH_

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace sp {
namespace fpn_transpose {

constexpr int kCams = 6;
constexpr int kChannels = 256;
constexpr int kSpatial = 14960;
constexpr int kSpatialPerBlock = 64;
constexpr int kBlocks = kCams * ((kSpatial + kSpatialPerBlock - 1) / kSpatialPerBlock);

// Input [6,256,14960] half, output [6,14960,256] half. One CTA owns 64
// spatial positions for one camera; channel pairs are staged in shared memory.
__global__ __launch_bounds__(256) void fpn_transpose_kernel(
    const half* input, half* output) {
  const int cam = blockIdx.x / ((kSpatial + kSpatialPerBlock - 1) / kSpatialPerBlock);
  const int spatial_block = blockIdx.x - cam * ((kSpatial + kSpatialPerBlock - 1) / kSpatialPerBlock);
  const int sbase = spatial_block * kSpatialPerBlock;
  __shared__ half2 tile[kSpatialPerBlock][kChannels / 2];
  for (int c2base = 0; c2base < kChannels / 8; ++c2base) {
    const int s = threadIdx.x / 4;
    const int c2 = c2base * 4 + threadIdx.x % 4;
    const int c = c2 * 2;
    const int gs = sbase + s;
    if (gs < kSpatial) {
      const size_t si0 = ((static_cast<size_t>(cam) * kChannels + c) * kSpatial) + gs;
      tile[s][c2] = __halves2half2(input[si0], input[si0 + kSpatial]);
    } else {
      tile[s][c2] = __halves2half2(__float2half(0.0f), __float2half(0.0f));
    }
  }
  __syncthreads();
  const int c2 = threadIdx.x;
  if (c2 < kChannels / 2) {
    for (int s = 0; s < kSpatialPerBlock; ++s) {
      if (sbase + s < kSpatial) {
        const size_t di = ((static_cast<size_t>(cam) * kSpatial + sbase + s) * kChannels) + c2 * 2;
        *reinterpret_cast<half2*>(&output[di]) = tile[s][c2];
      }
    }
  }
}

inline void launch_fpn_transpose(const half* input, half* output,
                                 cudaStream_t stream) {
  fpn_transpose_kernel<<<kBlocks, 256, 0, stream>>>(input, output);
}

// TRT 8.6 may assign FLOAT to the plugin input even when the ONNX Cast says
// fp16.  Accept float input and write the required fp16 output directly.
__global__ __launch_bounds__(256) void fpn_transpose_float_to_half_kernel(
    const float* input, half* output) {
  constexpr int kFloatSpatialPerBlock = 32;
  constexpr int kFloatBlocksPerCam = (kSpatial + kFloatSpatialPerBlock - 1) /
                                     kFloatSpatialPerBlock;
  const int cam = blockIdx.x / kFloatBlocksPerCam;
  const int spatial_block = blockIdx.x - cam * kFloatBlocksPerCam;
  const int sbase = spatial_block * kFloatSpatialPerBlock;
  __shared__ float2 tile[kFloatSpatialPerBlock][kChannels / 2];
  for (int c2base = 0; c2base < kChannels / 8; ++c2base) {
    const int s = threadIdx.x / 4;
    const int c2 = c2base * 4 + threadIdx.x % 4;
    const int c = c2 * 2;
    const int gs = sbase + s;
    if (s < kFloatSpatialPerBlock && gs < kSpatial) {
      const size_t si0 = ((static_cast<size_t>(cam) * kChannels + c) * kSpatial) + gs;
      tile[s][c2] = make_float2(input[si0], input[si0 + kSpatial]);
    } else if (s < kFloatSpatialPerBlock) {
      tile[s][c2] = make_float2(0.0f, 0.0f);
    }
  }
  __syncthreads();
  const int c2 = threadIdx.x;
  if (c2 < kChannels / 2) {
    for (int s = 0; s < kFloatSpatialPerBlock; ++s) {
      if (sbase + s < kSpatial) {
        const size_t di = ((static_cast<size_t>(cam) * kSpatial + sbase + s) * kChannels) + c2 * 2;
        *reinterpret_cast<half2*>(&output[di]) =
            __floats2half2_rn(tile[s][c2].x, tile[s][c2].y);
      }
    }
  }
}

inline void launch_fpn_transpose(const float* input, half* output,
                                 cudaStream_t stream) {
  constexpr int blocks = kCams * ((kSpatial + 31) / 32);
  fpn_transpose_float_to_half_kernel<<<blocks, 256, 0, stream>>>(input, output);
}

}  // namespace fpn_transpose
}  // namespace sp

#endif  // SP_FPN_TRANSPOSE_KERNEL_CUH_
