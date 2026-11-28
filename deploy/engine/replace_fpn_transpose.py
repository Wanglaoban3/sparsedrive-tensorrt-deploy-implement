# -*- coding: utf-8 -*-
"""Replace only the final FPN Transpose+Reshape with an opaque plugin.

Working board recipe: --no-input-cast, then build with --int8 --fp16.
The explicit-Cast variant is retained for experiments but measured slower.
"""
import argparse
import json
from pathlib import Path

import onnx
from onnx import TensorProto, helper


OUTPUT = "/Reshape_9_output_0"
INPUT = "/Concat_8_output_0"
DROP = ["/Transpose", "/Reshape_9"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--no-input-cast", action="store_true",
                    help="omit the explicit fp16 input Cast (requires --fp16 build)")
    args = ap.parse_args()
    model = onnx.load(str(args.src))
    graph = model.graph
    before_io = [x.SerializeToString() for x in list(graph.input) + list(graph.output)]
    before_inits = [x.SerializeToString() for x in graph.initializer]
    names = {node.name for node in graph.node}
    if not set(DROP).issubset(names):
        raise RuntimeError("tail nodes missing")
    if not any(node.output[0] == INPUT for node in graph.node):
        raise RuntimeError("Concat_8 producer missing")
    plugin_input = INPUT if args.no_input_cast else INPUT + "_plugin_input_f16"
    plugin_output = OUTPUT + "_plugin_half"
    plugin = helper.make_node("FpnTranspose", [plugin_input], [plugin_output],
                              name="FpnTranspose_0", domain="SparseDrive")
    identity = helper.make_node("Identity", [plugin_output], [OUTPUT],
                                name="FpnTranspose_0_identity")
    new_nodes = []
    inserted = False
    for node in graph.node:
        if node.name == "/Transpose":
            if not args.no_input_cast:
                new_nodes.append(helper.make_node(
                    "Cast", [INPUT], [plugin_input],
                    name="FpnTranspose_0_input_f16_cast", to=TensorProto.FLOAT16))
            new_nodes.extend([plugin, identity])
            inserted = True
        if node.name not in DROP:
            new_nodes.append(node)
    if not inserted:
        raise RuntimeError("insertion failed")
    del graph.node[:]
    graph.node.extend(new_nodes)
    # TRT 8.6 can ignore Cast-driven dtype propagation through Reshape/Concat.
    # Pin every plugin boundary explicitly.  When enabled, the input Cast
    # also forces a legal half input if the parser infers Concat as FLOAT.
    value_info = {
        INPUT: [1, 6, 256, 14960],
        plugin_input: [1, 6, 256, 14960],
        plugin_output: [1, 89760, 256],
        OUTPUT: [1, 89760, 256],
    }
    for level, shape in enumerate(([1, 6, 256, 11264],
                                   [1, 6, 256, 2816],
                                   [1, 6, 256, 704],
                                   [1, 6, 256, 176])):
        value_info[f"/img_neck/fpn_convs.{level}/conv/Conv_output_0_to16"] = shape
        value_info[f"/Reshape_{5 + level}_output_0"] = shape
    existing = {x.name: x for x in graph.value_info}
    for name, shape in value_info.items():
        vi = existing.get(name)
        if vi is None:
            vi = helper.make_tensor_value_info(name, TensorProto.FLOAT16, shape)
            graph.value_info.append(vi)
        else:
            vi.type.tensor_type.elem_type = TensorProto.FLOAT16
            vi.type.tensor_type.ClearField("shape")
            for dim in shape:
                vi.type.tensor_type.shape.dim.add().dim_value = dim
    domains = {x.domain: x.version for x in model.opset_import}
    if domains.get("SparseDrive", 0) < 1:
        model.opset_import.append(helper.make_opsetid("SparseDrive", 1))
    known = ({x.name for x in graph.initializer} | {x.name for x in graph.input}
             | {out for node in graph.node for out in node.output if out})
    dangling = [x for node in graph.node for x in node.input if x and x not in known]
    if dangling:
        raise RuntimeError(f"dangling inputs: {dangling[:6]}")
    if before_io != [x.SerializeToString() for x in list(graph.input) + list(graph.output)]:
        raise RuntimeError("public IO changed")
    if before_inits != [x.SerializeToString() for x in graph.initializer]:
        raise RuntimeError("initializers changed")
    onnx.checker.check_model(model, False)
    args.dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(args.dst))
    report = {"src": str(args.src), "dst": str(args.dst), "input": INPUT,
              "output": OUTPUT, "removed_nodes": len(DROP),
              "explicit_input_cast_f16": not args.no_input_cast,
              "identity_boundary": True,
              "public_io_unchanged": True, "initializers_unchanged": True}
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
