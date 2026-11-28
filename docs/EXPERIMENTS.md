# Experiment index

This file separates adopted changes from measured negative results. Detailed logs, commands and raw evidence are in [`OPTIMIZATION_SUMMARY.md`](OPTIMIZATION_SUMMARY.md); final metrics are in [`results/`](results/).

## Adopted

| Direction | Why it works | Measured result |
|---|---|---|
| Trunk INT8 + protected FP head | Separates quantization math from TRT tactic damage; split engines avoid the single-engine map regression | map about -0.4 pt vs FP32 in the controlled quantization study |
| DFA v11 vectorized gather | 48 B/anchor entry deduplication, warp-level 8-channel `uint4` taps, adaptive split | module about 1.18× vs v8; workspace about 5× smaller |
| DFA hybrid planner | det benefits from warp-per-anchor; map needs block-level parallelism | 12 calls 5.3515→4.9306 ms |
| DFA gather group-weight selection | Select one 32-bit word before half→float conversion; read only 8 B corner weights | module 4.621→4.327 ms; hd 20.335→20.188 ms |
| LearnableFC KPS plugin | Replaces five batch=900 skinny GEMVs with one small kernel | 32.8 µs/call, bit-exact; hd p50 about -0.38 ms |
| DFA sampling-layout plugins | Opaque boundaries avoid TRT 8.6 Myelin/NVRTC layout fusion failures | full hd engine builds and passes closed-loop gate |
| FPN tail transpose | Replaces only the final layout transform; preserves surrounding fusion | trtexec 15.255→14.990 ms |
| MP query-only q180 | Keeps full 900-row state/ABI; prunes only query compute and matching temporal K/V | MP p50 9.060→4.712 ms; EPA unchanged vs q200 |
| Fused preprocessing + CUDA graph | Removes launches/copies and keeps recursive state on GPU | pre about 0.98 ms; graph capture about +15.5% throughput |
| Production hardening | Watchdog, graph-mode golden, MD5 selftest, telemetry, fault injection | 20,350-frame run, zero skips, SELFTEST PASS |

## Rejected or blocked

| Direction | Hypothesis | Why it was rejected |
|---|---|---|
| Simple MP top-300 | Fewer rows should be faster | 8.641→4.028 ms, but recursive state was truncated; pedestrian EPA 0.5094→0.4142 |
| Shadow-history MP | Restore state outside the engine | Did not recover EPA; added complexity |
| MP QKV/O W8A8 | INT8 projections should reduce MP compute | q300q 5.225→6.805 ms; QDQ/reformat and fusion loss dominate |
| Full MP W8A8 | Quantize all large GEMMs | motion_reg rel-L2 44.3%, plan_reg 14.2%, L2 1.0845 |
| Full hd W8A8 / SmoothQuant | Numerical gate was acceptable | TRT 8.6 Myelin/NVRTC fails at Transpose/Reshape/FFN clusters; compiler blocker |
| Full 2:4 backbone | Sparse GEMMs should help | Probe GEMM 1.31×, but full backbone 15.249→21.973 ms after re-plan |
| Full 2:4 MP | Sparse attention/GEMMs should help | 8.706→8.670 ms, no meaningful gain |
| det bank450 | Narrower recursive bank should save time | `--f32-names` null-input crash fixed; accurate build then hits NVRTC no-implementation; no-f32 fallback 20.969→45.410 ms |
| FPN full channel pack | Avoid transpose entirely | Opaque boundary triggers global re-plan: 15.26→20.69 ms |
| FPN explicit input Cast | Force plugin input to fp16 | Adds 0.706 ms; total 15.230→15.994 ms |
| Map DFA split 31→32 | More gather parallelism | About 0.006 ms/call, within noise |
| Map DFA warp-tile ballot planner | Reduce per-sample atomics | Planner 0.159→0.163 ms; register pressure and ballot overhead |
| Zero-weight tap skipping | Skip inactive groups/corners | Branch overhead makes gather slower |
| Map-branch split | Isolate map head tactics | GPU-only account improved, chain benchmark only -0.26 ms; requires a fourth engine slot |
| Hand-written FlashAttention | Replace materialized attention | About 1.6 TFLOPS vs TRT about 5 TFLOPS; module +6.1 ms |
| DLA backbone | Offload conv work | DCN fallback + reformat; about 4× slower |
| Dual-stream overlap | Run bb2 parallel to hd+mp | iGPU SM contention; only about +3% throughput and large latency inflation |
| resq backbone variant | Reduce residual QDQ | +2.22 ms; det improves but map/ped EPA/L2 regress |
| DFA camera-projection factorization | Reduce repeated projection compute | TensorRT ONNX parser segfault; paused |
| TRT 10 upgrade | Unlock newer tactics and compiler fixes | Requires vendor JetPack 6.2 BSP with GMSL serdes support; unavailable |

## Reusable lessons

1. **Total time is the only speed metric.** Kernel and trtexec improvements are attribution signals, not acceptance.
2. **TensorRT 8.6 re-plans globally.** Opaque plugin boundaries and QDQ edits can improve one layer while destroying the rest of the engine.
3. **Recursive chains need closed-loop evaluation.** Tensor A/B is useful for structure and frame 0, but mAP/EPA/L2/collision decide correctness.
4. **Compiler failures are different from numerical failures.** A numerically valid W8A8 graph is not deployable if Myelin/NVRTC cannot compile it.
5. **Keep negative results.** They prevent repeated work and make the engineering trade-offs auditable.
