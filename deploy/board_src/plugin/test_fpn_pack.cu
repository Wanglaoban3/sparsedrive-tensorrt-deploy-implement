#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "fpn_pack_kernel.cuh"

static void ck(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
  }
}

int main() {
  constexpr int C = sp::fpn::kChannels;
  constexpr int Cams = sp::fpn::kCams;
  constexpr int Total = sp::fpn::kTotal;
  std::mt19937 rng(0);
  std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
  std::vector<std::vector<float>> h(4);
  std::vector<float*> d(4, nullptr);
  for (int l = 0; l < 4; ++l) {
    const size_t n = static_cast<size_t>(Cams) * C * sp::fpn::kHW[l];
    h[l].resize(n);
    for (auto& x : h[l]) x = dist(rng);
    ck(cudaMalloc(&d[l], n * sizeof(float)), "malloc input");
    ck(cudaMemcpy(d[l], h[l].data(), n * sizeof(float), cudaMemcpyHostToDevice), "copy input");
  }
  std::vector<half> href(static_cast<size_t>(Cams) * Total * C);
  std::vector<half> hout(href.size());
  for (int cam = 0; cam < Cams; ++cam) {
    for (int l = 0; l < 4; ++l) {
      for (int s = 0; s < sp::fpn::kHW[l]; ++s) {
        for (int c = 0; c < C; ++c) {
          const size_t si = ((static_cast<size_t>(cam) * C + c) * sp::fpn::kHW[l]) + s;
          const size_t di = ((static_cast<size_t>(cam) * Total + sp::fpn::kOffset[l] + s) * C) + c;
          href[di] = __float2half(h[l][si]);
        }
      }
    }
  }

  half* dout = nullptr;
  ck(cudaMalloc(&dout, hout.size() * sizeof(half)), "malloc output");
  cudaStream_t stream;
  ck(cudaStreamCreate(&stream), "stream");
  for (int i = 0; i < 20; ++i)
    sp::fpn::launch_fpn_pack(d[0], d[1], d[2], d[3], dout, stream);
  ck(cudaStreamSynchronize(stream), "warmup");
  ck(cudaMemcpy(hout.data(), dout, hout.size() * sizeof(half), cudaMemcpyDeviceToHost), "copy output");

  int mismatches = 0;
  for (size_t i = 0; i < hout.size(); ++i) {
    uint16_t a = 0, b = 0;
    std::memcpy(&a, &hout[i], sizeof(a));
    std::memcpy(&b, &href[i], sizeof(b));
    if (a != b) {
      if (mismatches < 10)
        std::printf("mismatch i=%zu got=%.6g ref=%.6g\\n", i,
                    __half2float(hout[i]), __half2float(href[i]));
      ++mismatches;
    }
  }
  std::printf("parity mismatches=%d/%zu\n", mismatches, hout.size());

  constexpr int iters = 100;
  cudaEvent_t begin, end;
  ck(cudaEventCreate(&begin), "event begin");
  ck(cudaEventCreate(&end), "event end");
  ck(cudaEventRecord(begin, stream), "record begin");
  for (int i = 0; i < iters; ++i)
    sp::fpn::launch_fpn_pack(d[0], d[1], d[2], d[3], dout, stream);
  ck(cudaEventRecord(end, stream), "record end");
  ck(cudaEventSynchronize(end), "sync end");
  float ms = 0.0f;
  ck(cudaEventElapsedTime(&ms, begin, end), "elapsed");
  const double avg_ms = ms / iters;
  const double bytes = static_cast<double>(hout.size()) * 6.0;  // f32 read + f16 write
  std::printf("fpn_pack avg_ms=%.4f effective_GBps=%.1f iters=%d\n",
              avg_ms, bytes / (avg_ms * 1e6), iters);

  cudaEventDestroy(begin);
  cudaEventDestroy(end);
  cudaStreamDestroy(stream);
  cudaFree(dout);
  for (auto* p : d) cudaFree(p);
  return 0;
}
