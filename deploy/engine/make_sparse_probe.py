# -*- coding: utf-8 -*-
"""Generate an exact FPN.0 QDQ Conv dense-vs-2:4 tactic probe."""
import argparse
import copy
import os
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper, helper, TensorProto


INPUT = "/img_neck/Add_2_output_0"
OUTPUT = "/img_neck/fpn_convs.0/conv/Conv_output_0_i8f32"
WEIGHT = "/img_neck/fpn_convs.0/conv/weight_quantizer/QuantizeLinear_output_0_int8"


def prune_2d4(w):
    a = np.asarray(w)
    if a.ndim != 4 or a.shape[1] % 4:
        raise RuntimeError(f"unexpected conv weight shape {a.shape}")
    out = a.copy()
    idx = np.argpartition(np.abs(a).reshape(a.shape[0], a.shape[1] // 4, 4, *a.shape[2:]),
                          kth=1, axis=2)[..., :2]
    # Build an explicit mask to avoid advanced-index ambiguity.
    mask = np.zeros_like(a, dtype=bool)
    a5 = np.abs(a).reshape(a.shape[0], a.shape[1] // 4, 4, *a.shape[2:])
    for o in range(a.shape[0]):
        for g in range(a.shape[1] // 4):
            for rs in np.ndindex(a.shape[2:]):
                vals = a5[o, g, :, *rs]
                for j in np.argsort(vals)[:2]:
                    mask[o, g * 4 + j, *rs] = True
    out[mask] = 0
    return out, mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("out_dir", type=Path)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model = onnx.load(str(args.src))
    graph = model.graph
    producer = {out: node for node in graph.node for out in node.output}
    if OUTPUT not in producer:
        raise RuntimeError("output producer missing")
    needed_nodes = set()
    stack = [OUTPUT]
    while stack:
        tensor = stack.pop()
        if tensor == INPUT:
            continue
        node = producer.get(tensor)
        if node is None:
            continue
        if node.name in needed_nodes:
            continue
        needed_nodes.add(node.name)
        for x in node.input:
            if x and x != INPUT:
                stack.append(x)
    nodes = [node for node in graph.node if node.name in needed_nodes]
    used = {x for node in nodes for x in node.input if x}
    inits = [init for init in graph.initializer if init.name in used]
    init_map = {init.name: numpy_helper.to_array(init) for init in inits}
    if WEIGHT not in init_map:
        raise RuntimeError("FPN.0 int8 weight initializer missing")
    pruned, mask = prune_2d4(init_map[WEIGHT])
    groups = np.abs(pruned).reshape(pruned.shape[0], pruned.shape[1] // 4, 4, *pruned.shape[2:])
    if np.max(np.count_nonzero(groups, axis=2)) > 2:
        raise RuntimeError("2:4 audit failed")

    input_shape = [6, 256, 64, 176]
    output_shape = [6, 256, 64, 176]
    for tag, weight in [("dense", init_map[WEIGHT]), ("2d4", pruned)]:
        local_inits = list(inits)
        for i, init in enumerate(local_inits):
            if init.name == WEIGHT:
                local_inits[i] = numpy_helper.from_array(weight, name=WEIGHT)
        vi_in = helper.make_tensor_value_info(INPUT, TensorProto.FLOAT, input_shape)
        vi_out = helper.make_tensor_value_info(OUTPUT, TensorProto.FLOAT, output_shape)
        g = helper.make_graph(nodes, "fpn0_sparse_probe_" + tag, [vi_in], [vi_out], local_inits)
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)],
                              producer_name="sparsedrive")
        m.ir_version = 8
        onnx.checker.check_model(m, False)
        onnx.save(m, str(args.out_dir / ("fpn0_" + tag + ".onnx")))

    rng = np.random.default_rng(0)
    x = rng.standard_normal(input_shape).astype(np.float32)
    x.tofile(args.out_dir / "input.bin")
    with open(args.out_dir / "manifest.tsv", "w", newline="\n") as f:
        f.write("input\tf32\t%s\tinput.bin\n" % ",".join(map(str, input_shape)))
    report = {
        "nodes": len(nodes), "initializers": len(inits),
        "weight_shape": list(init_map[WEIGHT].shape),
        "pruned_values": int(mask.sum()),
        "max_nonzero_per_4": int(np.max(np.count_nonzero(groups, axis=2))),
        "input_shape": input_shape, "output_shape": output_shape,
    }
    import json
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
