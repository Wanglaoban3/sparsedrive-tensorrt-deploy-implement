#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "learnable_fc_kernel.cuh"

static void ck(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
  }
}

int main() {
  constexpr int M = 900;
  constexpr int K = sp::kps::kK;
  constexpr int N = sp::kps::kN;
  std::mt19937 rng(0);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<half> ha(M * K), hw(K * N), hb(N), href(M * N), hout(M * N);
  for (auto& x : ha) x = __float2half(dist(rng));
  for (auto& x : hw) x = __float2half(dist(rng));
  for (auto& x : hb) x = __float2half(dist(rng));
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      float acc = 0.0f;
      for (int k = 0; k < K; ++k)
        acc = std::fma(__half2float(ha[m * K + k]),
                       __half2float(hw[k * N + n]), acc);
      const float mm = __half2float(__float2half_rn(acc));
      href[m * N + n] = __float2half_rn(mm + __half2float(hb[n]));
    }
  }

  half *da = nullptr, *dw = nullptr, *db = nullptr, *dout = nullptr;
  ck(cudaMalloc(&da, ha.size() * sizeof(half)), "malloc A");
  ck(cudaMalloc(&dw, hw.size() * sizeof(half)), "malloc W");
  ck(cudaMalloc(&db, hb.size() * sizeof(half)), "malloc b");
  ck(cudaMalloc(&dout, hout.size() * sizeof(half)), "malloc out");
  ck(cudaMemcpy(da, ha.data(), ha.size() * sizeof(half), cudaMemcpyHostToDevice), "copy A");
  ck(cudaMemcpy(dw, hw.data(), hw.size() * sizeof(half), cudaMemcpyHostToDevice), "copy W");
  ck(cudaMemcpy(db, hb.data(), hb.size() * sizeof(half), cudaMemcpyHostToDevice), "copy b");

  cudaStream_t stream;
  ck(cudaStreamCreate(&stream), "stream");
  for (int i = 0; i < 100; ++i)
    sp::kps::launch_learnable_fc(da, dw, db, dout, M, stream);
  ck(cudaStreamSynchronize(stream), "warmup");
  ck(cudaMemcpy(hout.data(), dout, hout.size() * sizeof(half), cudaMemcpyDeviceToHost), "copy out");

  double max_abs = 0.0, sum_sq = 0.0, ref_sq = 0.0;
  int mismatches = 0;
  for (size_t i = 0; i < hout.size(); ++i) {
    const float a = __half2float(hout[i]);
    const float b = __half2float(href[i]);
    max_abs = std::max(max_abs, static_cast<double>(std::abs(a - b)));
    sum_sq += (a - b) * (a - b);
    ref_sq += b * b;
    uint16_t out_bits = 0, ref_bits = 0;
    std::memcpy(&out_bits, &hout[i], sizeof(out_bits));
    std::memcpy(&ref_bits, &href[i], sizeof(ref_bits));
    if (out_bits != ref_bits) ++mismatches;
  }
  std::printf("parity max_abs=%g rel_l2=%g mismatches=%d/%zu\n",
              max_abs, std::sqrt(sum_sq / ref_sq), mismatches, hout.size());

  constexpr int iters = 2000;
  cudaEvent_t begin, end;
  ck(cudaEventCreate(&begin), "event begin");
  ck(cudaEventCreate(&end), "event end");
  ck(cudaEventRecord(begin, stream), "record begin");
  for (int i = 0; i < iters; ++i)
    sp::kps::launch_learnable_fc(da, dw, db, dout, M, stream);
  ck(cudaEventRecord(end, stream), "record end");
  ck(cudaEventSynchronize(end), "sync end");
  float ms = 0.0f;
  ck(cudaEventElapsedTime(&ms, begin, end), "elapsed");
  std::printf("learnable_fc M=%d K=%d N=%d avg_us=%.3f iters=%d\n",
              M, K, N, ms * 1000.0f / iters, iters);

  cudaEventDestroy(begin);
  cudaEventDestroy(end);
  cudaStreamDestroy(stream);
  cudaFree(da);
  cudaFree(dw);
  cudaFree(db);
  cudaFree(dout);
  return 0;
}
