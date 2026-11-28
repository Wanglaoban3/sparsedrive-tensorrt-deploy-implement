# -*- coding: utf-8 -*-
"""Replace five pathological det KPS MatMul+Add sites with LearnableFC.

Only layers 7/14/21/28/35 are dynamic runtime sites. Layer 0 is constant-folded
by TensorRT and all map KPS GEMMs are healthy, so both are left untouched.
The plugin consumes FP16 A[1,900,256], Wt[256,18], bias[18] and preserves the
original Add output tensor name.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


SITES = [7, 14, 21, 28, 35]


def node_by_name(graph, name):
    return next(node for node in graph.node if node.name == name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()

    model = onnx.load(str(args.src))
    graph = model.graph
    before_io = [x.SerializeToString() for x in list(graph.input) + list(graph.output)]
    before_inits = {x.name: x.SerializeToString() for x in graph.initializer}
    init = {x.name: numpy_helper.to_array(x) for x in graph.initializer}

    replacements = []
    drop = set()
    for layer in SITES:
        pre = f"/layers.{layer}/kps_generator/learnable_fc"
        mm = node_by_name(graph, pre + "/MatMul")
        add = node_by_name(graph, pre + "/Add")
        tr = node_by_name(graph, pre + "/Transpose")
        if mm.op_type != "MatMul" or add.op_type != "Add" or tr.op_type != "Transpose":
            raise RuntimeError(f"unexpected KPS node types at layer {layer}")
        if len(mm.input) != 2 or len(add.input) != 2 or len(tr.input) != 1:
            raise RuntimeError(f"unexpected KPS arity at layer {layer}")
        if mm.input[1] != tr.output[0] or add.input[1] != mm.output[0]:
            raise RuntimeError(f"unexpected KPS topology at layer {layer}")
        w_name = tr.input[0]
        b_name = next(x for x in add.input if x in init)
        w = init[w_name]
        b = init[b_name]
        if w.dtype != np.float16 or b.dtype != np.float16:
            raise RuntimeError(f"KPS weights must be FP16 at layer {layer}")
        if w.shape != (18, 256) or b.shape != (18,):
            raise RuntimeError(f"unexpected KPS weight shapes at layer {layer}: "
                               f"{w.shape}, {b.shape}")
        wt_name = w_name + "__learnable_fc_wt"
        if wt_name in init or any(x.name == wt_name for x in graph.initializer):
            raise RuntimeError(f"duplicate initializer {wt_name}")
        wt = np.ascontiguousarray(w.T)
        graph.initializer.append(numpy_helper.from_array(wt, name=wt_name))
        init[wt_name] = wt
        plugin = helper.make_node(
            "LearnableFC", [mm.input[0], wt_name, b_name], [add.output[0]],
            name=pre + "/LearnableFC", domain="SparseDrive")
        replacements.append((mm.name, plugin))
        drop.update([mm.name, add.name, tr.name])

    if len(replacements) != 5:
        raise RuntimeError(f"expected 5 replacements, got {len(replacements)}")
    insert_at = {name: node for name, node in replacements}
    new_nodes = []
    for node in graph.node:
        if node.name in drop:
            if node.name in insert_at:
                new_nodes.append(insert_at[node.name])
            continue
        new_nodes.append(node)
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
    current_inits = {x.name: x.SerializeToString() for x in graph.initializer}
    for name, raw in before_inits.items():
        if current_inits.get(name) != raw:
            raise RuntimeError(f"original initializer changed: {name}")
    if before_io != [x.SerializeToString() for x in list(graph.input) + list(graph.output)]:
        raise RuntimeError("public IO changed")
    plugins = [node for node in graph.node if node.op_type == "LearnableFC"]
    if len(plugins) != 5:
        raise RuntimeError(f"expected 5 plugin nodes, got {len(plugins)}")
    onnx.checker.check_model(model, False)

    args.dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(args.dst))
    report = {
        "src": str(args.src), "dst": str(args.dst),
        "replaced_sites": SITES, "plugin_nodes": [node.name for node in plugins],
        "added_initializers": 5, "removed_nodes": 15,
        "public_io_unchanged": True, "original_initializers_unchanged": True,
        "layer0_and_map_kps_untouched": True,
    }
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("saved", args.dst)


if __name__ == "__main__":
    main()
