# -*- coding: utf-8 -*-
"""Aggressive W8A8 sensitivity probe on the fixed 81-frame mini subset.

Compares FP32 (fp16 attention) with no-protection INT8 using either ModelOpt
max calibration or SmoothQuant. Evaluates det mAP/NDS and, when supported by
the dataset, map metrics. This is a numerical gate before any TRT rebuild.

Usage:
  python deploy/engine/aggressive_quant_probe.py --configs smoothquant
  python deploy/engine/aggressive_quant_probe.py --configs max,smoothquant
"""
import argparse
import copy
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(ROOT)
sys.path.append(os.path.join(ROOT, "deploy", "eval"))
os.chdir(ROOT)
os.environ.setdefault("SPARSEDRIVE_DFA_CHUNK", "256")
os.environ.setdefault("SPARSEDRIVE_DFA_PCHUNK", "32")

import projects.mmdet3d_plugin  # noqa: E402,F401
import mmcv  # noqa: E402
from mmcv import Config  # noqa: E402
import modelopt.torch.quantization as mtq  # noqa: E402

from eval_nuscenes import (  # noqa: E402
    build_eval_dataset, build_fp32, run_inference, DET_ONLY_EVAL_MODE,
    _load_weights, keep_modules_for_groups,
)
from flashmha_qkv import pack_to_linears  # noqa: E402
from qat import calib_inputs_from_train  # noqa: E402

MAP_ONLY_EVAL_MODE = dict(
    with_det=False,
    with_tracking=False,
    with_map=True,
    with_motion=False,
    with_planning=False,
    tracking_threshold=0.2,
    motion_threshhold=0.2,
)


def build_aggressive(cfg, cfg_path, ckpt, method, protect_groups=None):
    from mmdet.models import build_detector
    model = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
    pack_to_linears(model)
    _load_weights(model, ckpt)
    model.cuda().eval()
    cfg2 = Config.fromfile(cfg_path)
    wrapper, calib_inputs = calib_inputs_from_train(cfg2, model, 16)
    bn_backup = {k: v.detach().clone() for k, v in model.state_dict().items()
                 if "running_mean" in k or "running_var" in k
                 or "num_batches_tracked" in k}

    def calib(m):
        m.eval()
        with torch.no_grad():
            for x in calib_inputs:
                m(*x)

    qcfg = mtq.INT8_SMOOTHQUANT_CFG if method == "smoothquant" else mtq.INT8_DEFAULT_CFG
    print("quant config", method, qcfg, flush=True)
    mtq.quantize(wrapper, qcfg, calib)
    if protect_groups:
        keep_modules_for_groups(wrapper, protect_groups)
    if bn_backup:
        model.load_state_dict(bn_backup, strict=False)
    model.cuda().eval()
    return model


def eval_one(ds, outputs, tag, mode, kind):
    d = copy.copy(ds)
    out_dir = os.path.join(ROOT, "deploy", "artifacts", "eval_aggr_" + tag)
    d.work_dir = out_dir
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    try:
        ret = d.evaluate(copy.deepcopy(outputs), eval_mode=mode)
        summary = {k: float(v) for k, v in ret.items()
                   if isinstance(v, (int, float))}
    except Exception as e:
        summary = {"error": type(e).__name__ + ": " + str(e)}
    with open(os.path.join(out_dir, kind + "_summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("[eval]", tag, kind, "%.0fs" % (time.time() - t0),
          json.dumps(summary, ensure_ascii=False), flush=True)
    return kind, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="projects/configs/sparsedrive_small_stage2.py")
    ap.add_argument("--fp32-ckpt", default="ckpt/sparsedrive_stage2.pth")
    ap.add_argument("--configs", default="smoothquant")
    ap.add_argument("--protect-groups", default="")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--max-samples", type=int, default=81)
    ap.add_argument("--reuse", action="store_true", default=True)
    args = ap.parse_args()
    torch.manual_seed(0)
    np.random.seed(0)

    cfg = Config.fromfile(args.config)
    if cfg.get("custom_imports", None):
        from mmcv.utils import import_modules_from_strings
        import_modules_from_strings(**cfg.custom_imports)
    cfg.task_config["with_det"] = True
    cfg.task_config["with_map"] = True
    cfg.task_config["with_motion_plan"] = False
    if "head" in cfg.model:
        cfg.model.head.task_config = cfg.task_config
    cfg.model.train_cfg = None
    ds = build_eval_dataset(cfg, "v1.0-mini", None, None, args.max_samples)
    print("dataset", len(ds), ds.version, flush=True)

    groups = [g.strip() for g in args.protect_groups.split(",") if g.strip()]
    variants = [("fp32", None)]
    for m in [x for x in args.configs.split(",") if x]:
        tag = args.tag or (m + ("_" + "_".join(groups) if groups else ""))
        variants.append((tag, m))
    pool = ThreadPoolExecutor(max_workers=2)
    jobs, rows = [], {}
    for tag, method in variants:
        cache = os.path.join(ROOT, "deploy", "artifacts",
                             "eval_aggr_" + tag, "results_mini.pkl")
        if args.reuse and os.path.exists(cache):
            outputs = mmcv.load(cache)
            print("[%s] reuse" % tag, flush=True)
        else:
            t0 = time.time()
            model = build_fp32(args.config, args.fp32_ckpt) if method is None \
                else build_aggressive(cfg, args.config, args.fp32_ckpt, method, groups)
            outputs = run_inference(model, ds, attn_fp16=True)
            print("[%s] inference %.0fs" % (tag, time.time() - t0), flush=True)
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            mmcv.dump(outputs, cache)
            del model
            torch.cuda.empty_cache()
        jobs.append(pool.submit(eval_one, ds, outputs, tag,
                                DET_ONLY_EVAL_MODE, "det"))
        jobs.append(pool.submit(eval_one, ds, outputs, tag,
                                MAP_ONLY_EVAL_MODE, "map"))
        del outputs

    for job in jobs:
        job.result()
    # Read per-variant summaries for a clean tag->metrics mapping.
    rows = {}
    for tag, method in variants:
        out_dir = os.path.join(ROOT, "deploy", "artifacts", "eval_aggr_" + tag)
        rows[tag] = {}
        for kind in ("det", "map"):
            p = os.path.join(out_dir, kind + "_summary.json")
            if os.path.exists(p):
                rows[tag][kind] = json.load(open(p, encoding="utf-8"))
    out = os.path.join(ROOT, "deploy", "artifacts", "aggressive_quant_probe.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"n_frames": len(ds), "rows": rows}, f,
                  ensure_ascii=False, indent=2)
    print(json.dumps(rows, ensure_ascii=False, indent=2), flush=True)
    print("AGGRESSIVE_QUANT_PROBE_DONE", out, flush=True)


if __name__ == "__main__":
    main()
