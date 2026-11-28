# -*- coding: utf-8 -*-
"""残差共享 QDQ 手术（第二十七轮可行动作）：把 12 处块内残差 Add 的 skip
输入从 raw relu_2 输出改接到同一个 Q→DQ（下块 conv1 输入量化器），
让 backbone 全链 int8、TRT 可把 12 个 standalone Q 折进生产者 epilogue。

模式与阶段边界先例一致（downsample 消费共享 DQ）；scale 不变（复用已
标定好的 conv1 输入 scale），无需重标定；但残差多一次量化 = 数值变化，
必须过 81 帧闭环 det/map 门禁。

用法: python share_residual_qdq.py [--check]
产出: work_dirs/sparsedrive_small_stage2/sp_backbone2_resq.onnx
"""
import collections
import io
import os
import sys

import onnx

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                              line_buffering=True)
W = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "work_dirs", "sparsedrive_small_stage2")
SRC = os.path.join(W, "sp_backbone2.onnx")
DST = os.path.join(W, "sp_backbone2_resq.onnx")

m = onnx.load(SRC)
g = m.graph
prod = {}
for n in g.node:
    for o in n.output:
        prod[o] = n
cons = collections.defaultdict(list)
for n in g.node:
    for x in n.input:
        if x:
            cons[x].append(n.name)
by = {n.name: n for n in g.node}

# ---- 机械发现 12 个站点：Add 的某个输入 = 前一块 relu_2 输出，
#      且该张量恰好被 同块 conv1 input_quantizer Q + 本 Add 消费 ----
sites = []
for n in g.node:
    if n.op_type != "Add" or not n.name.startswith("/img_backbone/layer"):
        continue
    for k, x in enumerate(n.input):
        p = prod.get(x)
        if p is None or p.op_type != "Relu" or "relu_2" not in p.name:
            continue
        cs = cons.get(x, [])
        qs = [c for c in cs if c.endswith("conv1/input_quantizer/QuantizeLinear")]
        if len(cs) != 2 or len(qs) != 1:
            continue
        q = by[qs[0]]
        dqs = [c for c in g.node if c.op_type == "DequantizeLinear"
               and c.input[0] == q.output[0]]
        assert len(dqs) == 1, (q.name, len(dqs))
        dq = dqs[0]
        dq_cons = cons.get(dq.output[0], [])
        # 手术前 DQ 只喂同块 conv1（Add 还在吃 raw——本手术要改的正是这个）
        conv_name = q.name.replace("input_quantizer/QuantizeLinear", "Conv")
        assert dq_cons == [conv_name], (dq.name, dq_cons, conv_name)
        sites.append((n.name, k, x, q.name, dq.output[0]))
assert len(sites) == 12, sites
print("发现 %d 个站点:" % len(sites))
for s in sites:
    print("  %-44s skip=%s" % (s[0].replace("/img_backbone/", ""), s[2].split("/")[-2]))

if "--check" in sys.argv:
    raise SystemExit(0)

# ---- 手术：Add 的 skip 输入改接 DQ 输出 ----
sig_before = sorted((n.name, n.op_type) for n in g.node)
for add_name, k, _, _, dq_out in sites:
    add = by[add_name]
    assert add.input[k] != dq_out
    add.input[k] = dq_out

# ---- 验证 ----
cons = collections.defaultdict(list)
for n in g.node:
    for x in n.input:
        if x:
            cons[x].append(n.name)
for add_name, k, raw, q_name, dq_out in sites:
    assert by[add_name].input[k] == dq_out
    cs = cons.get(raw, [])
    assert cs == [q_name], (raw, cs)  # raw f32 现在只剩 Q 一个消费者
    dq_cons = cons.get(dq_out, [])
    conv_name = q_name.replace("input_quantizer/QuantizeLinear", "Conv")
    assert sorted(dq_cons) == sorted([conv_name, add_name]), dq_cons
assert sig_before == sorted((n.name, n.op_type) for n in g.node), "拓扑被改!"
print("12 处改接完成; 节点集合/名字/op 类型零变化")

mi = onnx.shape_inference.infer_shapes(m, strict_mode=True)
print("shape_inference strict OK")
onnx.checker.check_model(m)
print("checker OK")
n_q = sum(1 for n in g.node if n.op_type == "QuantizeLinear"
          and "input_quantizer" in n.name)
n_add_dq = sum(1 for n in g.node if n.op_type == "Add"
               and any(prod.get(i) is not None and prod[i].op_type ==
                       "DequantizeLinear" for i in n.input))
print("act-Q 仍为 %d (零增删); skip 走 DQ 的 Add = %d (期望 12)"
      % (n_q, n_add_dq))
assert n_q == 55 and n_add_dq == 12

onnx.save(m, DST)
print("SAVED", DST, "size=%.1fMB" % (os.path.getsize(DST) / 1e6))
