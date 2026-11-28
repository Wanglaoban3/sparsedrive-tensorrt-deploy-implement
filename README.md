# SparseDrive TensorRT Deployment on NVIDIA Orin X

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

End-to-end deployment of [SparseDrive](https://github.com/swc-17/SparseDrive) (CVPR 2024) on NVIDIA Orin X: ONNX export, PTQ/QDQ, TensorRT engines, custom CUDA plugins, recursive closed-loop inference, evaluation and production hardening.

The repository keeps the upstream training stack and adds the missing path from checkpoint to a running board node.

## Final result

Production, 5 fps, 20,350 frames on Orin X:

| Stage | p50 |
|---|---:|
| Preprocess | 0.976 ms |
| Backbone + FPN (`bb2`) | 14.591 ms |
| Detection + map head (`hd`) | 17.927 ms |
| Motion + planning (`mp`) | 4.712 ms |
| Postprocess | 0.158 ms |
| **GPU total** | **38.370 ms** |
| **Service latency** | **38.417 ms** |

Baseline: **43.760 ms GPU / 43.737 ms service**. Improvement: **12.3% / 12.2%**, with zero skipped frames in the 20,350-frame run.

Accuracy on the same 81-frame mini protocol:

| Metric | Native PyTorch FP32 | Final deployed | Delta |
|---|---:|---:|---:|
| det mAP | 0.4256 | 0.4163 | -0.93 pt |
| det NDS | 0.4798 | 0.4721 | -0.77 pt |
| map mAP | 0.7512 | 0.7478 | -0.34 pt |
| car EPA | 0.6141 | 0.6041 | -1.00 pt |
| pedestrian EPA | 0.5019 | 0.4981 | -0.37 pt |
| planning L2 | 0.7638 m | 0.7459 m | -1.79 cm |
| object-box collision | 0.242% | 0.161% | -0.081 pp |

Raw metrics are in [`docs/results/`](docs/results/).

## What is included

- **Export and quantization**: static temporal ONNX, ModelOpt PTQ, QDQ folding, sensitivity analysis, selective FP32 protection.
- **TensorRT engines**: `bb2` (INT8 backbone/FPN), `hd` (FP16 head + plugins), `mp` (FP16 temporal motion/planning).
- **Custom CUDA plugins**:
  - DFA v11 vectorized gather with hybrid det/map planning and optimized group-weight lookup.
  - `LearnableFC` for five pathological skinny KPS GEMMs.
  - Opaque DFA sampling-layout transforms to avoid TRT 8.6 Myelin/NVRTC failures.
  - FPN tail transpose kernel.
- **Closed-loop node**: mapped shared memory, CUDA graph, double-buffered contexts, GPU-resident recursive state, D2D engine boundaries, CUDA postprocess.
- **Production shell**: systemd units, watchdog, selftest with graph-mode golden + MD5 fingerprints, telemetry, fault injection and soak tools.
- **Reproducible evaluation**: 81-frame det/map/EPA/L2/collision gates and module-level CUDA A/B tests.

## Architecture

```text
6 cameras
   │ mapped NV12, zero-copy GPU read
   ▼
CUDA preprocess
   ▼
e_bb2.engine  ── INT8 backbone + FPN, D2D boundary [1,89760,256] ──►
   ▼
e_hd.engine   ── det + map heads, KPS/DFA/sampling plugins ──►
   ▼
e_mp.engine   ── motion + planning, full 900-row recursive state ──►
   ▼
CUDA postprocess + seqlock result mailbox
```

The node runs as three systemd units:

```text
sp-filesrc@m3  →  sp-modelnode@m3  →  sp-trigger@m3
 frame source      closed-loop node     read-only rules
```

## Key optimizations and why they work

### 1. Query-only MP pruning (`q180`)

The original MP head computed all 900 detection queries every frame. The final graph keeps the external 900-row ABI and all recursive state updates, but computes only the top-180 queries plus their matching four-frame temporal K/V.

- MP p50: **9.060 → 4.712 ms**.
- 81-frame coverage guard: all detections above motion threshold `0.2` and planning collision threshold `0.5` remain selected.
- Recursive PyTorch parity: detection state is exact; selected motion rows stay within `5.3e-5` relative L2.

A simple top-300 version was faster but broke recursive state and pedestrian EPA. Query-only pruning preserves semantics instead of truncating history.

### 2. KPS and DFA sampling-layout plugins

TRT 8.6 compiled five skinny KPS GEMMs into batch=900 mini-GEMVs and fused DFA sampling layouts into failing Myelin regions.

- `LearnableFC`: one small CUDA kernel per site, bit-exact, about 32.8 µs per call.
- Twelve sampling-layout nodes become opaque `DFASamplingLayout` plugins.
- Node `hd` p50: **18.575 → 18.191 ms** in the controlled A/B.

The gain is intentionally modest: only five KPS sites are dynamic; layer 0 is constant-folded and map KPS was already healthy.

### 3. Map DFA gather optimization

The original gather converted all eight half group weights to float and then selected one. The final kernel selects one 32-bit word first, converts only the chosen half, and reads the meaningful 8 bytes of corner weights instead of a full 16-byte vector.

- DFA module total: **4.621 → 4.327 ms**.
- Whole `hd` engine: **20.335 → 20.188 ms**.
- Detection calls are bit-identical; map relative L2 stays below `9.5e-6`.

Rejected variants are documented: split 31→32 was negligible, warp-tile ballot planning was slower, and zero-weight tap skipping added branch overhead.

### 4. FPN tail transpose

The final FPN replaces only the last `Transpose + Reshape` with a half2 transpose kernel. It requires `--int8 --fp16` and no extra input Cast.

- `bb2` trtexec: **15.255 → 14.990 ms**.
- Production `bb2` p50: **14.591 ms**.

A full channel-packed layout was faster in isolation but triggered global re-planning and made the full backbone 5.4 ms slower. An explicit input Cast also erased the tail-kernel gain.

### 5. Production graph and hardening

CUDA graph capture, D2D engine boundaries, GPU-resident state and fused preprocessing remove launch and copy overhead. Watchdog, selftest, telemetry and fault injection make the result operable rather than a one-off benchmark.

## Measurement rules

This project treats **end-to-end closed-loop metrics** as the only acceptance gate:

1. Run the same 81-frame recursive chain before and after a change.
2. Evaluate det/map/EPA/L2/collision through the real decoders.
3. Use layer profiles only for attribution, never as proof of net speedup.
4. Re-run the old engine in the same board session.
5. Judge total `gpu_ms` / `svc_ms`, not isolated kernel time.

TensorRT 8.6 can globally re-plan a network after a local graph edit. A faster kernel does not guarantee a faster engine.

## Repository map

| Path | Purpose |
|---|---|
| `deploy/engine/` | ONNX export, quantization, graph surgery and MP probes |
| `deploy/board_src/plugin/` | DFA, KPS, sampling-layout and FPN CUDA plugins + tests |
| `deploy/board_src/prepost/` | Frame source, closed-loop node, postprocess, mailbox and safety |
| `deploy/board_src/runner/` | ONNX→TensorRT builder and engine runners |
| `deploy/ops/` | Gate, golden, install, fault injection, soak and profiling drivers |
| `deploy/eval/` | det/map/MP evaluation |
| `docs/OPTIMIZATION_SUMMARY.md` | Full optimization history, evidence and pitfalls |
| `docs/EXPERIMENTS.md` | Adopted/rejected experiment index |
| `docs/FULL_CHAIN_REPRO.md` | Reproduction guide |
| `docs/results/` | Curated FP32/final metrics and production latency |

## Quick start

```bash
git clone <your-public-repo-url>
cd sparsedrive-tensorrt-deploy-implement
pip install -r requirement.txt
# Optional: point evaluation drivers at a specific deploy environment.
export SPARSEDRIVE_PYTHON=/path/to/sparsedrive_deploy/python
```

Model weights, nuScenes data, ONNX graphs, TensorRT engines and calibration caches are not included. Prepare them as described in [`docs/FULL_CHAIN_REPRO.md`](docs/FULL_CHAIN_REPRO.md).

Board credentials are runtime-only:

```bash
export BOARD_HOST=<board-ip>
export BOARD_PASS=<board-password>
python deploy/spdeploy.py --help
```

Do not commit credentials, board addresses, engines, checkpoints or datasets.

## Reproduce the final candidate

```bash
# 1. Export query-only MP graph (external ABI remains 900 rows)
python deploy/engine/export_mp_onnx.py \
  --n-det 900 --core-n 180 --temporal-only \
  --out work_dirs/sparsedrive_small_stage2/v5_mp_q180q.onnx
python deploy/engine/fix_q300q_scatter.py \
  work_dirs/sparsedrive_small_stage2/v5_mp_q180q.onnx \
  work_dirs/sparsedrive_small_stage2/v5_mp_q180q_fix.onnx

# 2. Recursive numerical/coverage gate
python deploy/engine/mp_query_prune_recursive_probe.py --core-n 180 --frames 81

# 3. Board build, closed-loop gate and evaluation
#    See docs/FULL_CHAIN_REPRO.md for plugin compilation and engine flags.
python deploy/ops/mprod_gate.py mp
python deploy/ops/m10_eval_run.py <tag>
```

The final plugin is built from:

```bash
nvcc -O3 -arch=sm_87 -shared -Xcompiler -fPIC \
  -o libsparse_final_fpn_mapopt.so \
  dfaplug_v11.cu learnable_fc_plugin.cu \
  dfa_sampling_layout_plugin.cu fpn_transpose_plugin.cu -lnvinfer
```

## Negative results are part of the project

The following were measured and rejected, with reasons recorded in [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md):

- Full-head W8A8: numerical gate passed, TRT 8.6 Myelin/NVRTC could not compile it.
- MP QKV/O W8A8: QDQ/reformat overhead made q300q slower.
- Full 2:4 sparsity: probe GEMMs improved, full engines re-planned and became slower or neutral.
- `bank450`: builder crash fixed, accurate build blocked by NVRTC; unconstrained fallback was 2× slower.
- FPN full pack, explicit Cast, map-branch split, DLA, hand-written FlashAttention and dual-stream overlap: no end-to-end gain.
- TRT 10 upgrade: blocked by the missing vendor 6.x BSP for the board's GMSL serdes.

## License

MIT, inherited from the upstream SparseDrive repository. See [`LICENSE`](LICENSE).
