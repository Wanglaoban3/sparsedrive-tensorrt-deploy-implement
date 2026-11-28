# -*- coding: utf-8 -*-
"""Wrap all 12 DFA sampling-layout transforms in an opaque plugin.

Walks backward from each DeformableAggregation sampling input through an
optional same-shape Reshape_3 to the Transpose(0,2,3,1,4). The plugin preserves
the final tensor name and supports FLOAT->FLOAT or HALF->HALF.
"""
import argparse
import json
from pathlib import Path

import onnx
from onnx import helper


PERM = [0, 2, 3, 1, 4]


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
    producer = {out: node for node in graph.node for out in node.output}
    consumers = {}
    for node in graph.node:
        for tensor in node.input:
            if tensor:
                consumers.setdefault(tensor, []).append(node)

    replacements = {}
    drop = set()
    sites = []
    for dfa in graph.node:
        if dfa.op_type != "DeformableAggregation" or len(dfa.input) < 4:
            continue
        final_name = dfa.input[3]
        reshape = producer.get(final_name)
        if reshape is not None and reshape.op_type == "Reshape":
            transpose = producer.get(reshape.input[0])
            output_name = reshape.output[0]
            expected_consumers = [reshape]
            drop.add(reshape.name)
        else:
            transpose = reshape
            output_name = final_name
            expected_consumers = [dfa]
        if transpose is None or transpose.op_type != "Transpose":
            raise RuntimeError(f"unexpected sampling producer for {dfa.name}")
        perm = next((list(a.ints) for a in transpose.attribute if a.name == "perm"), [])
        if perm != PERM or len(transpose.input) != 1 or len(transpose.output) != 1:
            raise RuntimeError(f"unexpected sampling transpose at {dfa.name}")
        if consumers.get(transpose.output[0], []) != expected_consumers:
            raise RuntimeError(f"transpose has unexpected consumers at {dfa.name}")
        plugin = helper.make_node(
            "DFASamplingLayout", [transpose.input[0]], [output_name],
            name=transpose.name + "_DFASamplingLayout", domain="SparseDrive")
        replacements[transpose.name] = plugin
        drop.add(transpose.name)
        sites.append({"dfa": dfa.name, "transpose": transpose.name,
                      "reshape": reshape.name if reshape is not None else None,
                      "input": transpose.input[0], "output": output_name})

    if len(sites) != 12:
        raise RuntimeError(f"expected 12 DFA sampling sites, matched {len(sites)}")
    new_nodes = []
    for node in graph.node:
        if node.name in replacements:
            new_nodes.append(replacements[node.name])
        if node.name not in drop:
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
    if before_io != [x.SerializeToString() for x in list(graph.input) + list(graph.output)]:
        raise RuntimeError("public IO changed")
    if before_inits != [x.SerializeToString() for x in graph.initializer]:
        raise RuntimeError("initializers changed")
    plugins = [node for node in graph.node if node.op_type == "DFASamplingLayout"]
    if len(plugins) != 12:
        raise RuntimeError(f"expected 12 plugin nodes, got {len(plugins)}")
    onnx.checker.check_model(model, False)

    args.dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(args.dst))
    report = {"src": str(args.src), "dst": str(args.dst), "sites": sites,
              "plugin_nodes": len(plugins), "public_io_unchanged": True,
              "initializers_unchanged": True}
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("saved", args.dst)


if __name__ == "__main__":
    main()
