# -*- coding: utf-8 -*-
"""Apply static 2:4 magnitude pruning to eligible bb2 Conv INT8 weights."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


def prune(w):
    a = np.asarray(w)
    if a.ndim != 4 or a.shape[1] % 4:
        return None
    out = a.copy()
    mask = np.zeros_like(a, dtype=bool)
    for o in range(a.shape[0]):
        for g in range(a.shape[1] // 4):
            for rs in np.ndindex(a.shape[2:]):
                vals = np.abs(a[o, g * 4:(g + 1) * 4, *rs])
                for j in np.argsort(vals)[:2]:
                    mask[o, g * 4 + j, *rs] = True
    out[mask] = 0
    return out, int(mask.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()
    model = onnx.load(str(args.src))
    total = 0
    rows = []
    for init in model.graph.initializer:
        if "weight_quantizer/QuantizeLinear_output_0_int8" not in init.name:
            continue
        a = numpy_helper.to_array(init)
        result = prune(a)
        if result is None:
            continue
        pruned, count = result
        init.CopyFrom(numpy_helper.from_array(pruned, name=init.name))
        total += count
        rows.append({"name": init.name, "shape": list(a.shape), "pruned": count})
    if not rows:
        raise RuntimeError("no eligible conv weights found")
    onnx.checker.check_model(model, False)
    args.dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(args.dst))
    report = {"src": str(args.src), "dst": str(args.dst),
              "eligible_convs": len(rows), "pruned_values": total, "layers": rows}
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("eligible_convs", len(rows), "pruned_values", total)


if __name__ == "__main__":
    main()
