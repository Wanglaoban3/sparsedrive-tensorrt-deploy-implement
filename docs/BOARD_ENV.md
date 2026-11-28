# Orin X board environment

## Target platform

- NVIDIA Orin X, `sm_87`
- JetPack 5.1.5
- TensorRT 8.6.1.2
- CUDA 11.4
- Board access: `BOARD_HOST` and `BOARD_PASS` injected at runtime only

Do not modify the board's TRT/CUDA/JetPack/system packages. Build tools and deployment artifacts may be placed under `/usr/local/{bin,lib}`; `/opt/m0` is `noexec`, so scripts there must be invoked with `bash`.

## Final runtime combination

| Component | Artifact |
|---|---|
| Backbone + FPN | `e_bb2_fpntrans_nocast.engine` |
| Detection + map head | `e_hd_kpsplug_sampling.engine` |
| Motion + planning | `e_mp_q180q.engine` |
| Combined plugin | `/usr/local/lib/libsparse_final_fpn_mapopt.so` |
| DFA plan | `DFA_V11_PLAN=hybrid` |

The combined plugin contains:

- DFA v11 with optimized gather;
- `LearnableFC` KPS plugin;
- twelve `DFASamplingLayout` plugins;
- `FpnTranspose` plugin.

Engines bind plugins by name/version/namespace, so a compatible `.so` can be hot-swapped without rebuilding the engine. Changing engine or plugin MD5 requires regenerating the selftest golden.

## Build commands

```bash
# Combined plugin
nvcc -O3 -arch=sm_87 -shared -Xcompiler -fPIC \
  -o /usr/local/lib/libsparse_final_fpn_mapopt.so \
  dfaplug_v11.cu learnable_fc_plugin.cu \
  dfa_sampling_layout_plugin.cu fpn_transpose_plugin.cu -lnvinfer

# ONNX -> TensorRT builder
g++ -O2 -std=c++14 -o /usr/local/bin/onnx2engine2_new \
  onnx2engine.cpp -I /usr/local/cuda/include \
  -L /usr/local/cuda/lib64 -lnvinfer -lnvonnxparser -lcudart -ldl
```

`onnx2engine.cpp` skips null optional inputs while scanning QDQ zones for `--f32-names`; older binaries can segfault on graphs with optional inputs.

## Engine flags

```bash
# QDQ backbone: --int8 is mandatory
onnx2engine2_new sp_backbone2_fpntrans_nocast.onnx e_bb2_fpntrans_nocast.engine \
  --int8 --fp16 --plugins /usr/local/lib/libsparse_final_fpn_mapopt.so

# Head: FP16 + explicit FP32 protection list
onnx2engine2_new sp_head_kpsplug_sampling.onnx e_hd_kpsplug_sampling.engine \
  --fp16 --f32-names <head-f32-names.txt> \
  --plugins /usr/local/lib/libsparse_final_fpn_mapopt.so

# Query-only MP: external ABI remains 900 rows
onnx2engine2_new v5_mp_q180q_fix.onnx e_mp_q180q.engine \
  --fp16 --ws-mb 2048
```

## Profiling and gates

```bash
trtexec --loadEngine=<engine> --plugins=<combined-plugin.so> \
  --iterations=100 --warmUp=500 --avgRuns=10 \
  --dumpProfile --exportProfile=<profile.json>

python deploy/ops/mprod_gate.py mp
python deploy/ops/m10_eval_run.py <tag>
python deploy/ops/frame_log_stats.py <tag>
```

Use same-session old/new A/B. `trtexec` has no CUDA graph and is about 11% higher than node measurements; use it for attribution, not final latency.

## Selftest and rollback

Golden generation must match the production graph mode:

```bash
python deploy/ops/prod_golden.py gen --runs 10 \
  --bb2 e_bb2_fpntrans_nocast.engine \
  --hd e_hd_kpsplug_sampling.engine \
  --mp e_mp_q180q.engine \
  --plugin /usr/local/lib/libsparse_final_fpn_mapopt.so \
  --dfa-plan hybrid
```

The systemd unit uses `SP_BB2_NAME`, `SP_HD_NAME`, `SP_MP_NAME` and `SP_PLUGIN`. All four variables must exist in the env file; a missing model name expands to a directory and can cause `std::bad_alloc` during binding.

Known platform limits:

- TRT 8.6 fp32 NVRTC JIT is broken; use fp16 paths or explicit FP32 protection where the compiler supports them.
- Myelin can globally re-plan after graph edits.
- Orin iGPU does not support the standard VMM/CUDA-IPC cross-process paths; mapped shared memory is the deployed zero-copy mechanism.
- `/opt/m0` is a 26 GB partition; clean transient `*_out` gate dumps before long runs.
