# Results

All accuracy numbers use the same nuScenes mini 81-frame protocol (Boston 40 + Queenstown 41, scene boundary at frame 40).

| File | Meaning |
|---|---|
| `fp32_det.json`, `fp32_map.json`, `fp32_mp.json` | Native PyTorch FP32 reference |
| `final_det.json`, `final_map.json`, `final_mp.json` | Final deployed TensorRT/CUDA candidate |
| `production_latency.json` | 20,350-frame Orin X production p50 and artifact fingerprints |

Large dumps, ONNX graphs, engines, checkpoints and calibration caches are intentionally not included. See `docs/FULL_CHAIN_REPRO.md` to regenerate them.
