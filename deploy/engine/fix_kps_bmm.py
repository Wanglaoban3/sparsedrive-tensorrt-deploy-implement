# -*- coding: utf-8 -*-
"""learnable_fc skinny GEMM 2D 化手术（TRT 8.6 batch=900 GEMV 病理修复）。

**判定（2026-11-21 板上实测，第三十轮）：否决——零收益。** 2D 化引擎
e_hd_kps2d 链式 bench Δ-0.03ms=噪声；插入的 Reshape 被 Myelin 吸收为
视图（profile 0 残留），det ForeignNode 逐块 ±0.01ms 不动——batch=900
GEMV 是 Myelin 融合区内部 tactic 选择，图级 rank 变换到达不了。本脚本
留档：若未来走"det learnable_fc 拆出 fp16 岛走 f32 独立层"路线可复用
站点发现/B 侧 (K,N) 推导/夹心插入机器。详见 OPTIMIZATION_SUMMARY 第三十轮。

病理（2026-11-21 nsys 实锤）：det 头每层 kps_generator/learnable_fc =
[1,900,256]×[256,18]（fp16 岛，被 Myelin ForeignNode 吞并），TRT 8.6 编成
grid=4x1x900 的 batch=900 逐实例 GEMV（kernel trt_ampere_h16816gemm_128x64_
ldg8_nn_v1）→ 5 发×517µs ≈ 2.59ms/iter（有效带宽 ~17GB/s）。
nsys 反证：det layers.0 的 A 侧是全零常量 [1,900,256]（Tile_1 折叠进
initializer）→ TRT 建图期把该 MatMul 折掉，动态站点恰 5 个 = nsys 5 发/iter。
map 站点（[1,100,256]×[256,600]，N=600 真 GEMM）走 sm53_cublas_smallN
~10µs/发，健康，不动。

修法：每个 det 站点插 Reshape 夹心 —— A: [1,900,256]→[-1,256]（rank-2
M=900），输出 [900,18]→[1,-1,18]（下游形状零漂移）。数值等价（reshape 是
连续视图，无重排），赌 TRT 对 rank-2 M=900 GEMM 换正常 tactic。

站点判据（数据驱动）：B 侧沿生产者链回溯（Transpose→翻转 dims、DQ/Cast/
Identity 穿透、直连 initializer 停止）得有效 [K,N]；只对 N<=64 的 skinny
站点动手（det N=18 通过，map N=600 跳过）；A 侧是 initializer 的常量站点
跳过（TRT 必折叠，动了也没意义）。
"""
import io
import os
import sys

import onnx
from onnx import TensorProto, helper, numpy_helper

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                              line_buffering=True)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "work_dirs", "sparsedrive_small_stage2",
                   "sp_head.onnx")
DST = os.path.join(ROOT, "work_dirs", "sparsedrive_small_stage2",
                   "sp_head_kps2d.onnx")
if len(sys.argv) > 1:
    SRC = sys.argv[1]
if len(sys.argv) > 2:
    DST = sys.argv[2]

SKINNY_N = 64  # N<=64 视为 skinny（病理类）；map N=600 是真 GEMM 不动

m = onnx.load(SRC)
g = m.graph

inits = {i.name: i for i in g.initializer}

prod = {}
for i, n in enumerate(g.node):
    for s in n.output:
        prod[s] = i
cons = {}
for i, n in enumerate(g.node):
    for s in n.input:
        cons.setdefault(s, []).append(i)


def resolve_b(name):
    """B 侧回溯：Transpose 翻转 dims，DQ/Cast/Identity 穿透，initializer 停。
    返回 (有效 [K, N] 或 None, 路径说明)"""
    cur = name
    transposed = False
    hops = []
    for _ in range(8):
        t = inits.get(cur)
        if t is not None:
            dims = list(t.dims)
            if transposed:
                dims = dims[::-1]
            if len(dims) != 2:
                return None, hops + ["init_dims=%s" % dims]
            return dims, hops + ["init%s%s" % (dims, "_T" if transposed else "")]
        i = prod.get(cur)
        if i is None:
            return None, hops + ["DANGLING"]
        n = g.node[i]
        hops.append(n.op_type)
        if n.op_type == "Transpose":
            transposed = not transposed
            cur = n.input[0]
        elif n.op_type in ("DequantizeLinear", "Cast", "Identity"):
            cur = n.input[0]
        else:
            return None, hops + ["STOP@%s" % n.op_type]
    return None, hops + ["DEEP"]


sites = []
for i, n in enumerate(g.node):
    if n.op_type == "MatMul" and "learnable_fc" in n.name:
        sites.append({"name": n.name, "out": n.output[0], "mm_idx": i})
print("learnable_fc MatMul 站点:", len(sites))

plan = []
for p in sites:
    mm = next(n for n in g.node if n.output and n.output[0] == p["out"])
    p["ain"] = mm.input[0]
    kd, hops = resolve_b(mm.input[1])
    p["b_path"] = "->".join(hops[-2:])
    if kd is None:
        p["skip"] = "B不可解(%s)" % p["b_path"]
        plan.append(p)
        continue
    k_dim, n_dim = kd
    p["K"], p["N"] = k_dim, n_dim
    if n_dim > SKINNY_N:
        p["skip"] = "N=%d 非 skinny" % n_dim
        plan.append(p)
        continue
    if mm.input[0] in inits:
        p["skip"] = "A=常量(TRT折叠)"
        plan.append(p)
        continue
    if mm.input[0] not in prod:
        p["skip"] = "A=外部输入"
        plan.append(p)
        continue
    plan.append(p)

print("\n== 站点清单 ==")
for p in plan:
    print("  %-72s K=%-4s N=%-5s %s" % (p["name"][1:73], p.get("K"),
                                        p.get("N"), p.get("skip", "APPLY")))

todo = [p for p in plan if "skip" not in p]
print("\napply:", len(todo))

# 第一步：改线（趁 cons 索引未因插入失效）——所有消费者改接 out_k2d
for p in todo:
    out = p["out"]
    n_rewired = 0
    for ci in cons.get(out, []):
        cn = g.node[ci]
        for j, s in enumerate(cn.input):
            if s == out:
                cn.input[j] = out + "_k2d"
                n_rewired += 1
    p["rewired"] = n_rewired
    assert n_rewired >= 1, "%s 无消费者被改线" % out

# 第二步：插节点（按 mm 位置从后往前，索引不漂移；节点按输出名重解析）
for p in sorted(todo, key=lambda x: -x["mm_idx"]):
    out = p["out"]
    mm_idx = next(i for i, n in enumerate(g.node)
                  if n.output and n.output[0] == out)
    mm = g.node[mm_idx]
    shp_in = helper.make_tensor(out + "_k2d_is", TensorProto.INT64, [2],
                                [-1, p["K"]])
    shp_out = helper.make_tensor(out + "_k2d_os", TensorProto.INT64, [3],
                                 [1, -1, p["N"]])
    g.initializer.extend([shp_in, shp_out])
    rs_in = helper.make_node(
        "Reshape", [mm.input[0], shp_in.name], [out + "_k2d_a"],
        name=out + "_k2d/rs_in")
    rs_out = helper.make_node(
        "Reshape", [out, shp_out.name], [out + "_k2d"],
        name=out + "_k2d/rs_out")
    g.node.insert(mm_idx, rs_in)
    mm.input[0] = out + "_k2d_a"
    # mm 现位于 mm_idx+1；rs_out 插在其后（mm_idx+2）
    g.node.insert(mm_idx + 2, rs_out)
    print("  %s: rewired %d consumers" % (out[-56:], p["rewired"]))

applied = sum(1 for n in g.node if n.name.endswith("_k2d/rs_out"))
print("inserted rs_out:", applied)
assert applied == len(todo), "插入数与计划不符"

# 全图悬空引用断言（防 rewiring 漏改；"" = ONNX 可选输入惯例，跳过）
known = {i.name for i in g.initializer} | {i.name for i in g.input} | \
    {s for n in g.node for s in n.output}
dangling = [s for n in g.node for s in n.input if s and s not in known]
assert not dangling, "悬空输入: %s" % dangling[:6]
print("dangling check OK")

print("checker...")
onnx.checker.check_model(m)
print("checker OK")
onnx.save(m, DST)
print("saved:", DST, "%.1f MB" % (os.path.getsize(DST) / 1e6))
