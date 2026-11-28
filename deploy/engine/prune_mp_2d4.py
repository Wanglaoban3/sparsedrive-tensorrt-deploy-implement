# -*- coding: utf-8 -*-
"""Magnitude-prune constant MP MatMul weights to static 2:4 along K."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()
    model = onnx.load(str(args.src))
    init = {x.name: x for x in model.graph.initializer}
    targets = []
    for node in model.graph.node:
        if node.op_type != "MatMul" or len(node.input) < 2 or node.input[1] not in init:
            continue
        w = numpy_helper.to_array(init[node.input[1]])
        if w.ndim == 2 and w.shape[0] % 4 == 0 and w.size >= 4096:
            targets.append((node.name, node.input[1], w))
    rows = []
    for node_name, name, w in targets:
        out = w.copy()
        mask = np.zeros_like(w, dtype=bool)
        grouped = np.abs(w).reshape(w.shape[0] // 4, 4, w.shape[1])
        for g in range(grouped.shape[0]):
            for n in range(grouped.shape[2]):
                for j in np.argsort(grouped[g, :, n])[:2]:
                    mask[g * 4 + j, n] = True
        out[mask] = 0
        init[name].CopyFrom(numpy_helper.from_array(out, name=name))
        rows.append({"node": node_name, "weight": name, "shape": list(w.shape),
                     "pruned": int(mask.sum())})
    if not rows:
        raise RuntimeError("no eligible MatMul weights")
    onnx.checker.check_model(model, False)
    args.dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(args.dst))
    report = {"src": str(args.src), "dst": str(args.dst), "matmuls": len(rows),
              "pruned_values": sum(x["pruned"] for x in rows), "layers": rows}
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("pruned MatMuls", len(rows), "values", report["pruned_values"])


if __name__ == "__main__":
    main()
