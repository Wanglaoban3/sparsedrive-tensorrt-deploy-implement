#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "fpn_transpose_kernel.cuh"

static void ck(cudaError_t e, const char* what) {
  if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}

int main() {
  constexpr int C = sp::fpn_transpose::kChannels;
  constexpr int S = sp::fpn_transpose::kSpatial;
  constexpr int N = sp::fpn_transpose::kCams * C * S;
  std::mt19937 rng(0);
  std::uniform_real_distribution<float> dist(-4, 4);
  std::vector<half> h(N), ref(N), out(N);
  for (auto& x : h) x = __float2half(dist(rng));
  for (int cam = 0; cam < 6; ++cam)
    for (int c = 0; c < C; ++c)
      for (int s = 0; s < S; ++s)
        ref[((cam * S + s) * C) + c] = h[((cam * C + c) * S) + s];
  half *d = nullptr, *dout = nullptr;
  ck(cudaMalloc(&d, N * sizeof(half)), "malloc in");
  ck(cudaMalloc(&dout, N * sizeof(half)), "malloc out");
  ck(cudaMemcpy(d, h.data(), N * sizeof(half), cudaMemcpyHostToDevice), "copy in");
  cudaStream_t stream; ck(cudaStreamCreate(&stream), "stream");
  for (int i = 0; i < 50; ++i) sp::fpn_transpose::launch_fpn_transpose(d, dout, stream);
  ck(cudaStreamSynchronize(stream), "warmup");
  ck(cudaMemcpy(out.data(), dout, N * sizeof(half), cudaMemcpyDeviceToHost), "copy out");
  int mismatches = 0;
  for (int i = 0; i < N; ++i) {
    uint16_t a = 0, b = 0;
    std::memcpy(&a, &out[i], sizeof(a));
    std::memcpy(&b, &ref[i], sizeof(b));
    if (a != b) ++mismatches;
  }
  cudaEvent_t begin, end; ck(cudaEventCreate(&begin), "event begin"); ck(cudaEventCreate(&end), "event end");
  constexpr int iters = 100;
  ck(cudaEventRecord(begin, stream), "record begin");
  for (int i = 0; i < iters; ++i) sp::fpn_transpose::launch_fpn_transpose(d, dout, stream);
  ck(cudaEventRecord(end, stream), "record end"); ck(cudaEventSynchronize(end), "sync end");
  float ms = 0; ck(cudaEventElapsedTime(&ms, begin, end), "elapsed");
  std::printf("fpn_transpose mismatches=%d/%d avg_ms=%.4f\n", mismatches, N, ms / iters);
  cudaEventDestroy(begin); cudaEventDestroy(end);

  std::vector<float> f(N), fref(N);
  std::vector<half> fout(N);
  for (auto& x : f) x = dist(rng);
  for (int cam = 0; cam < 6; ++cam)
    for (int c = 0; c < C; ++c)
      for (int s = 0; s < S; ++s)
        fref[((cam * S + s) * C) + c] = f[((cam * C + c) * S) + s];
  float *df = nullptr;
  half *dfout = nullptr;
  ck(cudaMalloc(&df, N * sizeof(float)), "malloc float in");
  ck(cudaMalloc(&dfout, N * sizeof(half)), "malloc float-to-half out");
  ck(cudaMemcpy(df, f.data(), N * sizeof(float), cudaMemcpyHostToDevice), "copy float in");
  for (int i = 0; i < 50; ++i) sp::fpn_transpose::launch_fpn_transpose(df, dfout, stream);
  ck(cudaStreamSynchronize(stream), "float warmup");
  ck(cudaMemcpy(fout.data(), dfout, N * sizeof(half), cudaMemcpyDeviceToHost), "copy float-to-half out");
  int fmismatches = 0;
  for (int i = 0; i < N; ++i) {
    half expected = __float2half(fref[i]);
    if (std::memcmp(&fout[i], &expected, sizeof(half)) != 0) ++fmismatches;
  }
  ck(cudaEventCreate(&begin), "event float begin"); ck(cudaEventCreate(&end), "event float end");
  ck(cudaEventRecord(begin, stream), "record float begin");
  for (int i = 0; i < iters; ++i) sp::fpn_transpose::launch_fpn_transpose(df, dfout, stream);
  ck(cudaEventRecord(end, stream), "record float end"); ck(cudaEventSynchronize(end), "sync float end");
  float fms = 0; ck(cudaEventElapsedTime(&fms, begin, end), "float elapsed");
  std::printf("fpn_transpose_float mismatches=%d/%d avg_ms=%.4f\n", fmismatches, N, fms / iters);
  cudaEventDestroy(begin); cudaEventDestroy(end); cudaStreamDestroy(stream);
  cudaFree(d); cudaFree(dout); cudaFree(df); cudaFree(dfout);
  return (mismatches == 0 && fmismatches == 0) ? 0 : 1;
}
