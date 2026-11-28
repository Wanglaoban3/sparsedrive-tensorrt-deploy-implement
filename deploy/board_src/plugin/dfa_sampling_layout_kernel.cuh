#ifndef SP_DFA_SAMPLING_LAYOUT_KERNEL_CUH_
#define SP_DFA_SAMPLING_LAYOUT_KERNEL_CUH_

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace sp {
namespace dfa_layout {

// Input  [B, 6, A, P, 2]
// Output [B, A, P, 6, 2]
// One CTA per (batch, anchor); each lane copies one (camera, point) xy pair.
template <typename T>
__global__ __launch_bounds__(128) void dfa_sampling_layout_kernel(
    const T* input, T* output, int batch, int anchors, int points) {
  const int cameras = 6;
  const int linear_anchor = blockIdx.x;
  const int b = linear_anchor / anchors;
  const int a = linear_anchor - b * anchors;
  if (b >= batch) return;
  for (int idx = threadIdx.x; idx < cameras * points; idx += blockDim.x) {
    const int c = idx / points;
    const int p = idx - c * points;
    const size_t src = (((static_cast<size_t>(b) * cameras + c) * anchors + a) * points + p) * 2;
    const size_t dst = (((static_cast<size_t>(b) * anchors + a) * points + p) * cameras + c) * 2;
    output[dst] = input[src];
    output[dst + 1] = input[src + 1];
  }
}

template <typename T>
inline void launch_dfa_sampling_layout(const T* input, T* output,
                                       int batch, int anchors, int points,
                                       cudaStream_t stream) {
  dfa_sampling_layout_kernel<T><<<batch * anchors, 128, 0, stream>>>(
      input, output, batch, anchors, points);
}

}  // namespace dfa_layout
}  // namespace sp

#endif  // SP_DFA_SAMPLING_LAYOUT_KERNEL_CUH_
