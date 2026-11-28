# -*- coding: utf-8 -*-
"""Replace query-only index_copy scatter/shape machinery with plain ScatterND.

Works for any static core_n (inferred from the exported Unsqueeze shape) and
restores the real 900-row motion output shapes after ONNX simplification.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


DROP = [
    "/ConstantOfShape_22", "/Shape_48", "/ScatterElements", "/Equal_21",
    "/Where_20", "/Expand_27", "/ScatterElements_1",
    "/ConstantOfShape_23", "/Shape_51", "/ScatterElements_2", "/Equal_22",
    "/Where_21", "/Expand_28", "/ScatterElements_3",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--core-n", type=int, default=None,
                    help="selected query count; inferred from Unsqueeze_137 by default")
    args = ap.parse_args()
    model = onnx.load(str(args.src))
    graph = model.graph
    core_n = args.core_n
    if core_n is None:
        vi = next((x for x in graph.value_info
                   if x.name == "/Unsqueeze_137_output_0"), None)
        if vi is None or len(vi.type.tensor_type.shape.dim) != 3:
            raise RuntimeError("cannot infer core_n; pass --core-n")
        core_n = vi.type.tensor_type.shape.dim[1].dim_value
    if core_n is None or core_n <= 0:
        raise RuntimeError("invalid core_n")
    names = {node.name for node in graph.node}
    required = {"/Unsqueeze_137_output_0", "/layers.21/Squeeze_output_0",
                "/layers.21/Reshape_output_0"}
    produced = {out for node in graph.node for out in node.output}
    if not required.issubset(produced):
        raise RuntimeError(f"missing scatter inputs: {required - produced}")
    drop = {name for name in DROP if name in names}
    removed_outputs = {out for node in graph.node if node.name in drop for out in node.output}
    kept = [node for node in graph.node if node.name not in drop]
    live_inputs = {x for node in kept for x in node.input if x}
    bad = removed_outputs & live_inputs
    if bad:
        raise RuntimeError(f"removed outputs still consumed: {sorted(bad)[:8]}")
    del graph.node[:]
    graph.node.extend(kept)

    initializers = {x.name for x in graph.initializer}
    additions = [numpy_helper.from_array(np.zeros((1, core_n, 1), dtype=np.int64),
                                          name="motion_scatter_batch_zero")]
    graph.node.append(helper.make_node(
        "Concat", ["motion_scatter_batch_zero", "/Unsqueeze_137_output_0"],
        ["motion_scatter_indices"], name="motion_scatter_indices_concat", axis=-1))
    specs = [
        ("motion_cls", [1, 900, 6], -1.0e9, "/layers.21/Squeeze_output_0"),
        ("motion_reg", [1, 900, 6, 12, 2], 0.0, "/layers.21/Reshape_output_0"),
    ]
    for output, shape, fill, update in specs:
        out_vi = next((x for x in graph.output if x.name == output), None)
        if out_vi is None:
            raise RuntimeError(f"missing graph output {output}")
        out_vi.type.tensor_type.ClearField("shape")
        for dim in shape:
            out_vi.type.tensor_type.shape.dim.add().dim_value = dim
        shape_name = output + "_scatter_shape"
        if shape_name in initializers:
            raise RuntimeError("duplicate scatter initializer")
        additions.append(numpy_helper.from_array(np.asarray(shape, dtype=np.int64),
                                                  name=shape_name))
        fill_tensor = numpy_helper.from_array(np.asarray([fill], dtype=np.float32),
                                               name=output + "_scatter_fill_value")
        graph.node.extend([
            helper.make_node("ConstantOfShape", [shape_name],
                             [output + "_scatter_base"], name=output + "_ScatterBase",
                             value=fill_tensor),
            helper.make_node("ScatterND", [output + "_scatter_base",
                                           "motion_scatter_indices", update],
                             [output], name=output + "_ScatterND"),
        ])
    graph.initializer.extend(additions)
    onnx.checker.check_model(model, False)
    args.dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(args.dst))
    report = {"src": str(args.src), "dst": str(args.dst),
              "core_n": core_n, "removed_nodes": sorted(drop),
              "added_scatternd": 2, "public_io_unchanged": True}
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
