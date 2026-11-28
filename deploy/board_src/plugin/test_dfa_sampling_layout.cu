#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "dfa_sampling_layout_kernel.cuh"

static void ck(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
  }
}

template <typename T>
static void run_case(int anchors, int points) {
  constexpr int B = 1, C = 6, K = 2;
  const size_t n = static_cast<size_t>(B) * C * anchors * points * K;
  std::mt19937 rng(0);
  std::uniform_real_distribution<float> dist(-10.0f, 10.0f);
  std::vector<T> h(n), ref(n), out(n);
  for (auto& x : h) x = static_cast<T>(dist(rng));
  for (int b = 0; b < B; ++b)
    for (int a = 0; a < anchors; ++a)
      for (int p = 0; p < points; ++p)
        for (int c = 0; c < C; ++c)
          for (int k = 0; k < K; ++k) {
            const size_t si = (((static_cast<size_t>(b) * C + c) * anchors + a) * points + p) * K + k;
            const size_t di = (((static_cast<size_t>(b) * anchors + a) * points + p) * C + c) * K + k;
            ref[di] = h[si];
          }
  T *d = nullptr, *dout = nullptr;
  ck(cudaMalloc(&d, n * sizeof(T)), "malloc in");
  ck(cudaMalloc(&dout, n * sizeof(T)), "malloc out");
  ck(cudaMemcpy(d, h.data(), n * sizeof(T), cudaMemcpyHostToDevice), "copy in");
  cudaStream_t stream;
  ck(cudaStreamCreate(&stream), "stream");
  for (int i = 0; i < 100; ++i)
    sp::dfa_layout::launch_dfa_sampling_layout(d, dout, B, anchors, points, stream);
  ck(cudaStreamSynchronize(stream), "warmup");
  ck(cudaMemcpy(out.data(), dout, n * sizeof(T), cudaMemcpyDeviceToHost), "copy out");
  int mismatches = 0;
  for (size_t i = 0; i < n; ++i)
    if (std::memcmp(&out[i], &ref[i], sizeof(T)) != 0) ++mismatches;
  cudaEvent_t begin, end;
  ck(cudaEventCreate(&begin), "event begin");
  ck(cudaEventCreate(&end), "event end");
  constexpr int iters = 1000;
  ck(cudaEventRecord(begin, stream), "record begin");
  for (int i = 0; i < iters; ++i)
    sp::dfa_layout::launch_dfa_sampling_layout(d, dout, B, anchors, points, stream);
  ck(cudaEventRecord(end, stream), "record end");
  ck(cudaEventSynchronize(end), "sync end");
  float ms = 0;
  ck(cudaEventElapsedTime(&ms, begin, end), "elapsed");
  std::printf("A=%d P=%d sizeof=%zu mismatches=%d/%zu avg_us=%.3f\n",
              anchors, points, sizeof(T), mismatches, n, ms * 1000 / iters);
  cudaEventDestroy(begin);
  cudaEventDestroy(end);
  cudaStreamDestroy(stream);
  cudaFree(d);
  cudaFree(dout);
}

int main() {
  run_case<float>(900, 13);
  run_case<float>(100, 300);
  run_case<half>(900, 13);
  run_case<half>(100, 300);
  return 0;
}
