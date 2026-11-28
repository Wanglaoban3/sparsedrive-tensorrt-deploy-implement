# -*- coding: utf-8 -*-
"""Replace the bb2 FPN cast/reshape/concat/transpose tail with one FpnPack op.

The plugin reads the four native f32 [6,256,H,W] FPN outputs, rounds to FP16,
and writes the existing [1,89760,256] cam-major/channel-last boundary. Public
IO and all original initializers are preserved.
"""
import argparse
import json
from pathlib import Path

import onnx
from onnx import helper


OUTPUT = "/Reshape_9_output_0"
INPUTS = [f"/img_neck/fpn_convs.{i}/conv/Conv_output_0" for i in range(4)]
DROP = [
    "/img_neck/fpn_convs.0/conv/Conv_output_0_to16_cast",
    "/img_neck/fpn_convs.1/conv/Conv_output_0_to16_cast",
    "/img_neck/fpn_convs.2/conv/Conv_output_0_to16_cast",
    "/img_neck/fpn_convs.3/conv/Conv_output_0_to16_cast",
    "/Reshape_5", "/Reshape_6", "/Reshape_7", "/Reshape_8",
    "/Concat_8", "/Transpose", "/Reshape_9",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()

    model = onnx.load(str(args.src))
    graph = model.graph
    before_io = [x.SerializeToString() for x in list(graph.input) + list(graph.output)]
    before_inits = [x.SerializeToString() for x in graph.initializer]
    names = {node.name for node in graph.node}
    missing = set(DROP) - names
    if missing:
        raise RuntimeError(f"missing tail nodes: {sorted(missing)}")
    consumers = {}
    for node in graph.node:
        for tensor in node.input:
            if tensor:
                consumers.setdefault(tensor, []).append(node.name)
    for name in INPUTS:
        if consumers.get(name) != [f"/img_neck/fpn_convs.{INPUTS.index(name)}/conv/Conv_output_0_to16_cast"]:
            raise RuntimeError(f"unexpected consumers for {name}: {consumers.get(name)}")

    plugin = helper.make_node("FpnPack", INPUTS, [OUTPUT], name="FpnPack_0",
                              domain="SparseDrive")
    new_nodes = []
    inserted = False
    for node in graph.node:
        if node.name in DROP:
            if node.name == "/Reshape_5":
                new_nodes.append(plugin)
                inserted = True
            continue
        new_nodes.append(node)
    if not inserted:
        raise RuntimeError("failed to insert FpnPack")
    del graph.node[:]
    graph.node.extend(new_nodes)

    domains = {x.domain: x.version for x in model.opset_import}
    if domains.get("SparseDrive", 0) < 1:
        model.opset_import.append(helper.make_opsetid("SparseDrive", 1))
    known = ({x.name for x in graph.initializer}
             | {x.name for x in graph.input}
             | {out for node in graph.node for out in node.output if out})
    dangling = [x for node in graph.node for x in node.input if x and x not in known]
    if dangling:
        raise RuntimeError(f"dangling inputs: {dangling[:6]}")
    if before_io != [x.SerializeToString() for x in list(graph.input) + list(graph.output)]:
        raise RuntimeError("public IO changed")
    if before_inits != [x.SerializeToString() for x in graph.initializer]:
        raise RuntimeError("initializers changed")
    plugins = [node for node in graph.node if node.op_type == "FpnPack"]
    if len(plugins) != 1:
        raise RuntimeError(f"expected one FpnPack, got {len(plugins)}")
    onnx.checker.check_model(model, False)

    args.dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(args.dst))
    report = {"src": str(args.src), "dst": str(args.dst), "inputs": INPUTS,
              "output": OUTPUT, "removed_nodes": len(DROP), "added_plugin_nodes": 1,
              "public_io_unchanged": True, "initializers_unchanged": True}
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("saved", args.dst)


if __name__ == "__main__":
    main()
