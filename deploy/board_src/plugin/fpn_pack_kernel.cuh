#ifndef SP_FPN_PACK_KERNEL_CUH_
#define SP_FPN_PACK_KERNEL_CUH_

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace sp {
namespace fpn {

constexpr int kCams = 6;
constexpr int kChannels = 256;
constexpr int kTotal = 14960;
constexpr int kH[4] = {64, 32, 16, 8};
constexpr int kW[4] = {176, 88, 44, 22};
constexpr int kHW[4] = {11264, 2816, 704, 176};
constexpr int kOffset[4] = {0, 11264, 14080, 14784};
#ifndef SP_FPN_SPATIAL
#define SP_FPN_SPATIAL 64
#endif
constexpr int kSpatialPerBlock = SP_FPN_SPATIAL;
#if SP_FPN_SPATIAL == 128
constexpr int kLevelBlocks[4] = {528, 132, 36, 12};
constexpr int kBlocks = 708;
#else
constexpr int kLevelBlocks[4] = {1056, 264, 66, 18};
constexpr int kBlocks = 1404;
#endif

template <typename T>
__device__ __forceinline__ float load_f32(T value);

template <>
__device__ __forceinline__ float load_f32<float>(float value) {
  return value;
}

template <>
__device__ __forceinline__ float load_f32<half>(half value) {
  return __half2float(value);
}

template <typename O>
__device__ __forceinline__ void store_pair(O* dst, half2 value);

template <>
__device__ __forceinline__ void store_pair<half>(half* dst, half2 value) {
  *reinterpret_cast<half2*>(dst) = value;
}

template <>
__device__ __forceinline__ void store_pair<float>(float* dst, half2 value) {
  dst[0] = __half2float(value.x);
  dst[1] = __half2float(value.y);
}

// One CTA owns 64/128 spatial positions for one camera/level and all 256
// channels. It performs exactly two barriers: coalesced NCHW loads into a
// shared half2 tile, then coalesced NHWC stores.
template <typename T, typename O>
__global__ __launch_bounds__(256) void fpn_pack_kernel(
    const T* in0, const T* in1, const T* in2, const T* in3, O* out) {
  const T* src[4] = {in0, in1, in2, in3};
  int b = blockIdx.x;
  int level = 0;
#if SP_FPN_SPATIAL == 128
  if (b >= 696) { b -= 696; level = 3; }
  else if (b >= 660) { b -= 660; level = 2; }
  else if (b >= 528) { b -= 528; level = 1; }
#else
  if (b >= 1386) { b -= 1386; level = 3; }
  else if (b >= 1320) { b -= 1320; level = 2; }
  else if (b >= 1056) { b -= 1056; level = 1; }
#endif
  int h = 0, w = 0, hw = 0, offset = 0;
  switch (level) {
    case 0: h = 64; w = 176; hw = 11264; offset = 0; break;
    case 1: h = 32; w = 88; hw = 2816; offset = 11264; break;
    case 2: h = 16; w = 44; hw = 704; offset = 14080; break;
    default: h = 8; w = 22; hw = 176; offset = 14784; break;
  }
  const int tiles = (hw + kSpatialPerBlock - 1) / kSpatialPerBlock;
  const int cam = b / tiles;
  const int spatial_block = b - cam * tiles;
  if (cam < 0 || cam >= kCams || spatial_block < 0 || spatial_block >= tiles) return;
  const int sbase = spatial_block * kSpatialPerBlock;
  const T* input = src[level];

  __shared__ half2 tile[kSpatialPerBlock][kChannels / 2];
  for (int soff = 0; soff < kSpatialPerBlock; soff += 64) {
    for (int c2base = 0; c2base < kChannels / 8; ++c2base) {
      const int s = soff + threadIdx.x / 4;
      const int c2 = c2base * 4 + threadIdx.x % 4;
      const int c = c2 * 2;
      const int gs = sbase + s;
      float v0 = 0.0f, v1 = 0.0f;
      if (gs < hw) {
        const int y = gs / w;
        const int x = gs - y * w;
        const size_t si0 = (((static_cast<size_t>(cam) * kChannels + c) * h + y) * w + x);
        const size_t si1 = si0 + static_cast<size_t>(h) * w;
        v0 = load_f32(input[si0]);
        v1 = load_f32(input[si1]);
      }
      tile[s][c2] = __halves2half2(__float2half_rn(v0), __float2half_rn(v1));
    }
  }
  __syncthreads();
  const int c2 = threadIdx.x;
  if (c2 < kChannels / 2) {
    for (int s = 0; s < kSpatialPerBlock; ++s) {
      if (sbase + s < hw) {
        const size_t dst_index = ((static_cast<size_t>(cam) * kTotal + offset + sbase + s) * kChannels + c2 * 2);
        store_pair(&out[dst_index], tile[s][c2]);
      }
    }
  }
}

#ifndef SP_FPN_GRID
#define SP_FPN_GRID kBlocks
#endif
inline void launch_fpn_pack(const float* in0, const float* in1,
                            const float* in2, const float* in3, half* out,
                            cudaStream_t stream) {
  fpn_pack_kernel<float, half><<<SP_FPN_GRID, 256, 0, stream>>>(in0, in1, in2, in3, out);
}

inline void launch_fpn_pack(const half* in0, const half* in1,
                            const half* in2, const half* in3, half* out,
                            cudaStream_t stream) {
  fpn_pack_kernel<half, half><<<SP_FPN_GRID, 256, 0, stream>>>(in0, in1, in2, in3, out);
}

inline void launch_fpn_pack(const float* in0, const float* in1,
                            const float* in2, const float* in3, float* out,
                            cudaStream_t stream) {
  fpn_pack_kernel<float, float><<<SP_FPN_GRID, 256, 0, stream>>>(in0, in1, in2, in3, out);
}

inline void launch_fpn_pack(const half* in0, const half* in1,
                            const half* in2, const half* in3, float* out,
                            cudaStream_t stream) {
  fpn_pack_kernel<half, float><<<SP_FPN_GRID, 256, 0, stream>>>(in0, in1, in2, in3, out);
}

}  // namespace fpn
}  // namespace sp

#endif  // SP_FPN_PACK_KERNEL_CUH_
