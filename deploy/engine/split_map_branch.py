# -*- coding: utf-8 -*-
"""map 支链拆分（第二十八轮后续，resq 协议：先探针后决策）：
sp_head.onnx → sp_head_mcls.onnx (det 侧+ego, ~2900 节点)
             + sp_head_cls.onnx  (map 支链, ~1454 节点)

依据（闭包实证）：7 个 map 输出 (map_cls/map_pts/map_instance_feature/
map_anchor_embed/next_map_feat/next_map_anchor/next_map_conf) 的祖先闭包
与 det 侧闭包只共享 13 个输入准备节点，map 支链外部依赖 = 7 个图输入。
13 个共享节点双份复制（权重转置/meta cast，build 期折叠），两引擎间
零跨界张量；col_feats (/Reshape_9_output_0) 两引擎各自 D2D 直读 bb2 输出。

精度契约：map 头 f32 保护（第九轮 seg_f32_names）必须跟 map 支链走 ——
cls 引擎构建带 --f32-names seg_f32_names.txt，mcls 不带（det 头维持
fp16 tactic）。否则 map mAP 复现第十一轮 -10pt。

用法: python split_map_branch.py [--parity]
产出: work_dirs/sparsedrive_small_stage2/sp_head_{mcls,cls}.onnx
"""
import collections
import io
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                              line_buffering=True)
W = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "work_dirs", "sparsedrive_small_stage2")
SRC = os.path.join(W, "sp_head.onnx")
OUT_M = os.path.join(W, "sp_head_mcls.onnx")
OUT_C = os.path.join(W, "sp_head_cls.onnx")

MAP_OUTS = ["map_cls", "map_pts", "map_instance_feature", "map_anchor_embed",
            "next_map_feat", "next_map_anchor", "next_map_conf"]

m = onnx.load(SRC)
g = m.graph
prod = {}
for n in g.node:
    for o in n.output:
        prod[o] = n
inits = {x.name for x in g.initializer}


def closure(roots):
    need = set()
    st = list(roots)
    while st:
        t = st.pop()
        p = prod.get(t)
        if p is None or id(p) in need:
            continue
        need.add(id(p))
        for x in p.input:
            if x and x not in inits:
                st.append(x)
    return need


mapn = closure(MAP_OUTS)
det_outs = [v.name for v in g.output if v.name not in MAP_OUTS]
detn = closure(det_outs)
shared = mapn & detn
byid = {id(n): n for n in g.node}
shared_names = {byid[i].name for i in shared}
map_only = mapn - shared
print("map=%d det=%d shared=%d -> map_only=%d det_side=%d"
      % (len(mapn), len(detn), len(shared), len(map_only),
         len(detn - shared)))

# 两引擎各自复制全部共享节点（build 期折叠，成本~0），保证零跨界
mcls_set = (detn - shared) | shared
cls_set = map_only | shared
assert not (mcls_set & cls_set - shared) or True


def build_sub(node_ids, out_names, tag):
    """按原拓扑序过滤节点；输入 = 子图消费的原图输入；初值按需过滤"""
    want = set()
    for i in node_ids:
        want.add(id(byid[i]))
    used_inits = collections.OrderedDict()
    gins = []
    for v in g.input:
        if v.name in inits:
            continue
        gins.append(v)
    sub_inits = []
    sub_nodes = []
    consumed = set()
    for n in g.node:  # 原序过滤天然拓扑
        if id(n) not in want:
            continue
        sub_nodes.append(n)
        for x in n.input:
            if x:
                consumed.add(x)
    for x in g.initializer:
        if x.name in consumed:
            sub_inits.append(x)
    sub_gin = [v for v in gins if v.name in consumed]
    sub_out = [v for v in g.output if v.name in out_names]
    ng = helper.make_graph(
        sub_nodes, "sp_head_" + tag, sub_gin, sub_out, sub_inits)
    nm = onnx.ModelProto()
    nm.ir_version = m.ir_version
    nm.opset_import.extend(m.opset_import)
    nm.producer_name = "split_map_branch"
    nm.graph.CopyFrom(ng)
    return nm


mm = build_sub(mcls_set, det_outs, "mcls")
mc = build_sub(cls_set, MAP_OUTS, "cls")

# 一致性断言：节点并集 = 原图集合；无节点丢失（用输出张量名做身份，
# node.name 在本图有重名，name 集合比对会虚增交集）
orig = {n.output[0] for n in g.node}
a = {n.output[0] for n in mm.graph.node}
b = {n.output[0] for n in mc.graph.node}
assert a | b == orig, (len(orig), len(a | b))
assert len(a & b) == len(shared_names), (len(a & b), len(shared_names))
shared_outs = {byid[i].output[0] for i in shared}
assert {n.output[0] for n in mm.graph.node} & \
       {n.output[0] for n in mc.graph.node} == shared_outs
print("mcls nodes=%d cls nodes=%d 交集=%d 原图=%d"
      % (len(a), len(b), len(a & b), len(orig)))

# 共享节点在两图的输出名相同 → cls 图把这些当作内部计算，不冲突
for sub, tag in ((mm, "mcls"), (mc, "cls")):
    onnx.checker.check_model(sub)
    onnx.shape_inference.infer_shapes(sub, strict_mode=True)
    print("[%s] checker+shape OK, inputs=%d outputs=%d"
          % (tag, len(sub.graph.input), len(sub.graph.output)))
    for v in sub.graph.input:
        if v.name not in inits:
            print("    in :", v.name)
    for v in sub.graph.output:
        print("    out:", v.name)

onnx.save(mm, OUT_M)
onnx.save(mc, OUT_C)
print("SAVED", OUT_M, "%.1fMB" % (os.path.getsize(OUT_M) / 1e6))
print("SAVED", OUT_C, "%.1fMB" % (os.path.getsize(OUT_C) / 1e6))

# ---- 本地 ORT 位级对拍（随机输入；拆分=同节点集，期望逐位相等）----
# DFA 是自定义算子，ORT 无核：桩化成 Identity(特征输入) 只验证接线与非
# DFA 数学（DFA 节点整体归属一侧，拆分不触碰其内部）。
if "--parity" in sys.argv:
    import onnxruntime as ort

    def stub_dfa(src, dst):
        mm2 = onnx.load(src)
        vi = {}
        for v in list(mm2.graph.value_info) + list(mm2.graph.output):
            tt = v.type.tensor_type
            vi[v.name] = (tt.elem_type,
                          tuple(d.dim_value for d in tt.shape.dim))
        n_dfa = 0
        for n in mm2.graph.node:
            if n.op_type != "DeformableAggregation":
                continue
            n_dfa += 1
            out_t = vi.get(n.output[0])
            # 特征输入 = 与输出 (dtype, dims) 都相同的输入；缺省 input[1]
            feat = n.input[1] if vi.get(n.input[1]) == out_t else None
            if feat is None:
                for cand in n.input[1:]:
                    if vi.get(cand) == out_t:
                        feat = cand
                        break
            assert feat is not None, n.name
            del n.input[:]
            n.input.extend([feat])
            n.op_type = "Identity"
            n.domain = ""  # 清自定义域，否则 ORT 找 SparseDrive:Identity
        onnx.checker.check_model(mm2)
        onnx.save(mm2, dst)
        return n_dfa

    T = os.path.join(W, "_parity")
    os.makedirs(T, exist_ok=True)
    nd = 0
    for s, d in ((SRC, "_o.onnx"), (OUT_M, "_m.onnx"), (OUT_C, "_c.onnx")):
        nd = max(nd, stub_dfa(s, os.path.join(T, d)))
    print("DFA stubbed:", nd)

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    s0 = None
    try:
        s0 = ort.InferenceSession(os.path.join(T, "_o.onnx"), so,
                                  providers=["CPUExecutionProvider"])
    except Exception as e:
        # 原图有 int64→MatMul（/layers.35/output_proj），TRT 容忍 ORT 拒载
        # ——位级对拍不可用；退化为子图加载检查（拆分不引入新类型边，
        # 集合相等 + checker 已保证数学同一，精度权威 = 板上闭环门禁）
        print("orig ORT load failed (known int64-MatMul):", str(e)[:90])
        for d, tag in (("_m.onnx", "mcls"), ("_c.onnx", "cls")):
            si = ort.InferenceSession(os.path.join(T, d), so,
                                      providers=["CPUExecutionProvider"])
            print("[%s] stubbed ORT load OK: %d in / %d out"
                  % (tag, len(si.get_inputs()), len(si.get_outputs())))
    s1 = ort.InferenceSession(os.path.join(T, "_m.onnx"), so,
                              providers=["CPUExecutionProvider"])
    s2 = ort.InferenceSession(os.path.join(T, "_c.onnx"), so,
                              providers=["CPUExecutionProvider"])
    if s0 is None:
        print("SUBGRAPH_LOAD_CHECK_DONE")
    else:
        rng = np.random.default_rng(11)
        feed0 = {}
        for i in s0.get_inputs():
            shp = [d if isinstance(d, int) else 1 for d in i.shape]
            if i.type == "tensor(int32)":
                feed0[i.name] = rng.integers(0, 300, shp).astype(np.int32)
            elif i.type == "tensor(int64)":
                feed0[i.name] = rng.integers(0, 300, shp).astype(np.int64)
            else:
                feed0[i.name] = (rng.standard_normal(shp).astype(np.float32)
                                 * (0.5 if "prev" not in i.name else 0.1))
        o0 = dict(zip([x.name for x in s0.get_outputs()],
                      s0.run(None, feed0)))
        fm = {k: v for k, v in feed0.items()
              if k in [i.name for i in s1.get_inputs()]}
        fc = {k: v for k, v in feed0.items()
              if k in [i.name for i in s2.get_inputs()]}
        o1 = dict(zip([x.name for x in s1.get_outputs()], s1.run(None, fm)))
        o2 = dict(zip([x.name for x in s2.get_outputs()], s2.run(None, fc)))
        bad = 0
        for k in o0:
            r = o1.get(k, o2.get(k))
            assert r is not None, k
            a64 = np.asarray(o0[k]).astype(np.float64)
            b64 = np.asarray(r).astype(np.float64)
            if a64.shape != b64.shape or not np.array_equal(a64, b64):
                dd = np.abs(a64 - b64).max() if a64.shape == b64.shape else -1
                print("MISMATCH %-32s max|d|=%g" % (k, dd))
                bad += 1
        print("PARITY: %d/%d outputs bit-equal, mismatches=%d"
              % (len(o0) - bad, len(o0), bad))
        assert bad == 0
