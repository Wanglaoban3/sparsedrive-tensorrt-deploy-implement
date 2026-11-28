# SparseDrive TensorRT 板端部署 —— 全链路完整复刻指南

> 更新 2026-11-28。本文是从训练权重到板端闭环节点的**端到端复刻手册**：
> 量化与敏感层分析、最终 q180 MP、KPS/DFA/FPN 插件、闭环门禁与量产运维。
> 深度细节见各专篇：
> 量化策略 [`deploy/engine/ONNX_QUANT_STRATEGY.md`](../deploy/engine/ONNX_QUANT_STRATEGY.md)；
> 优化历程与坑 [`OPTIMIZATION_SUMMARY.md`](OPTIMIZATION_SUMMARY.md)；
> 前后处理节点设计 [`PREPOST_OPS_DESIGN.md`](PREPOST_OPS_DESIGN.md)；
> 板子环境 [`BOARD_ENV.md`](BOARD_ENV.md)；日常速查仓库根 `AGENTS.md`（本地文件，不入库）。

## 0. 交付物与链路总览

```
ckpt/sparsedrive_stage2.pth (FP32)
   │  PTQ + QDQ folding + sensitivity analysis
   ▼
sparsedrive_int8_v5.onnx
   │  split + KPS/sampling-layout surgery       export_mp_onnx.py --core-n 180
   ├─ sp_backbone2_fpntrans.onnx ──► e_bb2_fpntrans_nocast.engine (14.591ms)
   └─ sp_head_kpsplug_sampling.onnx ─► e_hd_kpsplug_sampling.engine (17.927ms)
                                            v5_mp_q180q_fix.onnx ──► e_mp_q180q.engine (4.712ms)
   │  combined plugin: DFA v11 + LearnableFC + DFASamplingLayout + FpnTranspose
   ▼
sp_filesrc → sp_modelnode (CUDA graph, GPU-resident recursive state) → sp_result mailbox
```

最终交付为三引擎拆分链，插件 `/usr/local/lib/libsparse_final_fpn_mapopt.so`。
引擎按名字/版本/命名空间绑定插件，换兼容 `.so` 不需要重编引擎。

## 1. 关键指标

**生产延迟（Orin X，5fps，20,350 帧 p50）**

| 链路 | 延迟 | 说明 |
|---|---:|---|
| pre | 0.976ms | CUDA 前处理 |
| bb2 | 14.591ms | INT8 backbone/FPN + FPN tail plugin |
| hd | 17.927ms | FP16 head + KPS/DFA/sampling plugins |
| mp | 4.712ms | q180 query-only，外部 900 行 ABI |
| post | 0.158ms | CUDA 后处理 |
| **gpu 总时间** | **38.370ms** | 基线 43.760ms，-12.3% |
| **svc** | **38.417ms** | 基线 43.737ms，-12.2% |

**精度（mini 81 帧，场景边界 k=40）**

| 口径 | det mAP | NDS | map | EPA car/ped | L2 | col |
|---|---:|---:|---:|---:|---:|---:|
| PyTorch FP32 | 0.4256 | 0.4798 | 0.7512 | 0.6141/0.5019 | 0.7638 | 0.242% |
| 最终部署 | 0.4163 | 0.4721 | 0.7478 | 0.6041/0.4981 | 0.7459 | 0.161% |

原始 JSON 见 `docs/results/`。全量 val 历史结果仍保留在
`deploy/engine/ONNX_QUANT_STRATEGY.md`。

## 2. 阶段 0 —— 环境

- **本地**：准备一个含 torch/mmcv/nuScenes devkit/ModelOpt 的 Python 环境，
  导出/量化建议 CUDA GPU（P100 16GB 已验证）。无 mmcv 依赖的 map 评估可用
  系统 Python；需要部署环境时设置 `SPARSEDRIVE_PYTHON=<python-path>`。
- **板子（NVIDIA Orin X）**：SSH `root@<BOARD_IP>`，密码经环境变量
  `BOARD_PASS` 注入，paramiko 驱动
  （`deploy/board/board_m1.py` 的 `launch()`）。TRT 8.6.1.2 / JetPack / sm_87。
  **不动板子环境**；产物只放 `/usr/local/{bin,lib}`；`/opt/m0` noexec（脚本
  `bash x.sh` 调起）；板载只有 python2.7/3.8，对拍解析全在本地做。
- **数据**：mini val 81 帧来自 `data/infos/mini/nuscenes_infos_val.pkl`；
  引擎格式输入向量在 `work_dirs/board_vectors`（推板后= `/opt/m0/trt-dev/vec/mini`，
  每帧 `in_XX/` 目录 + `manifest.tsv`）；量化校准 16 样本在 `work_dirs/board_vectors_mtq`；
  节点模拟图像源 `work_dirs/nv12_r0`（`tools/make_nv12_manifest.py` 生成 manifest）。
- 板端引擎构建器 `/usr/local/bin/onnx2engine2`（源码 `deploy/board_src/runner/onnx2engine.cpp`），
  关键开关：`--f32-names list.txt`（按 ONNX 节点名精确保 FP32 层）、
  `--f32-substr a,b,c`（按名字子串）、`--f32-notq`（Q/DQ 邻接区外全 FP32）、
  `--plugins /usr/local/lib/libsparse_final_fpn_mapopt.so`。

## 3. 阶段 1 —— PyTorch 基线复现（一切精度对比的地板）

```bash
# FP32 mini 基线一键复现 (P100 ~3min): dump 引擎同格式张量到 evaldata\mini_sp32
python deploy/eval/infer_sp32_mini.py
# map 口径评估 + det 官方评估
python deploy\eval\eval_t6_mini_map.py --eng ...evaldata\mini_sp32 --art ...
python deploy/eval/eval_sp32_mini_det.py
# MP 头 PyTorch 基准 (EPA/L2/col 口径): infer_sp32_mp_mini.py + eval_mp_mini.py
```

注意：本 fork 曾把 eval 注意力分支改成纯 FP32，而 ckpt 是官方 flash_attn
**FP16 kernel** 训练的——FP32 注意力反而分布外，切回 fp16 找回 +0.22 NDS
（复现论文数字用 `eval_nuscenes.py --attn-fp16`）。全量 val 数字见 §1。

## 4. 阶段 2 —— 量化与敏感层分析（完整故事，含 head 量化为何放弃）

> 本段是"整条链路包括量化和敏感层分析"的正史。工具全部在 `deploy/`，
> 指标 JSON 在 `deploy/artifacts/`（组级敏感度 eval_grp_* 等）。

**① QKV 模块化手术**（`flashmha_qkv.py`）：FlashMHA 的 QKV 是打包裸参数
`in_proj_weight` + `F.linear`，MTQ 包不到 → 拆成 q/k/v 三个 nn.Linear
（逐位一致，`test_flashmha_qkv.py` 自测），量化模块 112→133、量化器 335→398。

**② 逐模块 leave-one-out 敏感度**（`ptq_sensitivity.py --calib-samples 16
--eval-samples 16`）：全 INT8 漂移、每模块留一敏感度排名、skip-topK 曲线。
**测量陷阱（v1/v2 报告作废原因）**：`mtq.quantize()` 会把模型翻成 train() 模式，
校准循环用 16 个批的统计覆盖 BN running_mean/var，留下 ~0.2 rel_l2 的
非量化漂移——修复：校准循环内强制 `model.eval()` + 校准后恢复 BN 缓冲区
（修复后全 INT8 rel_l2 0.4283→0.2563）。教训：**逐模块 rel_l2 排名是长尾、
头部全在噪声带内，skip-topK 无任务收益**。

**③ 组级任务口径敏感度**（`group_sensitivity.py`，最终选层依据）：功能组
留组法——每组保 FP 其余全量化，81 帧配对测 mAP/NDS（ModelOpt 校准模式前向
恒等只记 amax，组间可比）。结论（噪声底 ±0.005）：
- 全 INT8 任务损伤本身小（−0.009 mAP / −0.009 NDS）；
- **det_head_output（cls/quality 输出 12 模块）保 FP 几乎完全恢复**（−0.0006），
  与 rel_l2 排名（全是 backbone）完全不同；
- det_head_attn 保 FP 反而更差（误差补偿效应，勿保护）；FPN 量化零代价；
- 推荐保护组 = det_head_output（+backbone_deep 次优），其余保持 INT8。

**④ 交付量化口径 = trunk int8 + head float**：int8 覆盖 backbone/FPN/encoder/
FFN/QKV/out_proj/weights_fc；显式 fp16 只有两处（注意力内部 QK^T/PV MatMul、
kps GEMM）；LayerNorm/softmax/DFA 边界(loc/feat)保持 FP。

**⑤ head 量化为什么放弃（编译问题，非精度问题）**：曾计划 head 全量化/
fp16 链（最大化覆盖），板端实测两条编译侧拦路：
- **kps GEMM 走 fp16 链时 TRT 8.6 NVRTC JIT 损坏**（板端 TRT 8.6.1.2 的
  NVRTC 编译管线对这条链直接失败）；
- **Myelin unrolled MatMul 在无 QDQ 锚点时 signal 7 crash**（int8 图必须
  QDQ 结构标准化，`qdq_onnx_rewrite.py` 就是为此存在）。
  两者都属"引擎编译器行为"而非数值问题 → head 保持 float + 显式 fp16，
  int8 只注入 trunk。`--f32-names` 机制（第九轮补）就是给"保层"开的口子。

**⑧ 激进 SmoothQuant 再验证（2026-11-27）**：无保护 W8A8 的 81 帧数值
门禁通过（det -0.0021 mAP，map +0.0018），v5 raw-logits QDQ head 的公共
IO/scale 也合格；但 TRT 8.6 编译门禁失败。普通/`--strict`、冻结 DFA shape、
删 no-op Reshape、恒等 Gather、关闭 Myelin 聚类、KPS 保护、det attention/
FFN 保护、全 attention FP 均在同一 `layers.7/Transpose` Myelin/NVRTC 点
失败。全 attention FP 时仅剩 36 个 FFN/输出/状态 Q 仍复现，故激进 hd
W8A8 正式关闭，默认 `e_hd.engine` 不变。

**⑥ 归因终审（第十一轮，防再翻案）**：单引擎整图 map 一度 −10.4pt——
实验证明是**全图编译 tactic 损伤而非量化**：int8 trunk 注入 PyTorch 干净
（0.7420），拆分链 e_bb2+e_hd 复活到 0.7477（基线 0.7481）。拆分链由此
定为感知模块最终交付形态。

**⑦ QDQ 结构标准化**（`qdq_onnx_rewrite.py`）：权重 Q 折叠 int8 initializer、
Constant scale/zp 移共享 initializer、拓扑排序；135/134 条 Q→DQ 折叠链
ORT 重放逐位相等；DFA 12 个节点输入边全 FP 收尾（报告
`*_rewrite_report.json`）。产物：`sparsedrive_int8_v3_fold5.onnx`（交付图源）。

```bash
# 复刻命令 (sparsedrive_deploy 环境)
python deploy/engine/ptq_sensitivity.py --calib-samples 16 --eval-samples 16
python deploy/engine/render_ptq_report.py
python deploy/engine/group_sensitivity.py            # 组级 mAP/NDS 留组法
python deploy/engine/task_sentinel.py                # 81 帧配对任务哨兵
python deploy/engine/export_quant_onnx.py --checkpoint ckpt/sparsedrive_stage2.pth \
    --protect-groups det_head_output --attn-fp16 \
    --out work_dirs/sparsedrive_small_stage2/sparsedrive_int8_dho.onnx
python deploy/engine/qdq_onnx_rewrite.py work_dirs/.../sparsedrive_int8.onnx
```

## 5. 阶段 3 —— 拆分图手术与 MP 导出（本地）

| 图 | 产生方式 | 引擎 |
|---|---|---|
| `sparsedrive_fp32.onnx` (283MB) | 时序图导出（instance_t_matrix/time_interval 进图，静态 shape, opset13） | — |
| `sparsedrive_int8_v3_fold5.onnx` (173MB) | PTQ+QDQ 折叠（§4） | e_T6 |
| `sp_backbone2.onnx` (26MB) | `deploy/engine/split_engine.py`（拆分）+ `requant_fpn.py`（FPN 再量化口径） | e_bb2 |
| `sp_head.onnx` (93MB) | `deploy/engine/split_engine.py`：特征图+prev/metas → 19 输出 | e_hd |
| `sp_head_det/rest.onnx` | `deploy/engine/split_head.py`（二段拆分，P4 实验留档，无收益） | （留档） |
| `v5_mp_q180q_fix.onnx` | `export_mp_onnx.py --core-n 180` + `fix_q300q_scatter.py`；保留外部 900 行状态 ABI | e_mp_q180q |

保层清单：`map_f32_names.txt` / `seg_f32_names.txt`（`_gen_f32_names.py` 生成），
构建 e_T6/e_hd 时 `--f32-names` 传入——时序 bank/TopK 等对半精度敏感层强制 FP32。

## 6. 阶段 4 —— DFA 插件（板端 nvcc）

演进：v3 基线 → v8 交付（half2+FP16 IO → softmax 折入 → plan+gather 双内核，
累计 −19.6−7.5−14.7−6.3ms）+ 内置 v3 回退。**f16 物化调优在 sm_87 上
收益有限（P5 实测 1.6 vs 5 TFLOPS），不要再走手写 wmma 路线。**

```bash
# 最终合并插件 (缺 -lnvinfer 时 trtexec 加载报 undefined symbol: getPluginRegistry)
cd deploy/board_src/plugin
nvcc -O3 -arch=sm_87 -shared -Xcompiler -fPIC \
  -o /usr/local/lib/libsparse_final_fpn_mapopt.so \
  dfaplug_v11.cu learnable_fc_plugin.cu \
  dfa_sampling_layout_plugin.cu fpn_transpose_plugin.cu -lnvinfer
```

同名/同命名空间多版本 .so 并存安全（按路径显式 dlopen；TRT registry
先注册者生效）。最终插件 md5 `ac67a8a6...`；完整指纹见 `docs/results/production_latency.json`。

## 7. 阶段 5 —— 引擎构建（板端）

```bash
# 拆分链 (QDQ 显式量化图必须 --int8, 否则 "Int8 precision has been set
# for a layer or layer output, but int8 is not configured in the builder")
/usr/local/bin/onnx2engine2_new models/sp_backbone2_fpntrans_nocast.onnx \
  models/e_bb2_fpntrans_nocast.engine --int8 --fp16 \
  --plugins /usr/local/lib/libsparse_final_fpn_mapopt.so
/usr/local/bin/onnx2engine2_new models/sp_head_kpsplug_sampling.onnx \
  models/e_hd_kpsplug_sampling.engine --fp16 --f32-names seg_f32_names.txt \
  --plugins /usr/local/lib/libsparse_final_fpn_mapopt.so
/usr/local/bin/onnx2engine2_new models/v5_mp_q180q_fix.onnx \
  models/e_mp_q180q.engine --fp16 --ws-mb 2048
```

以上为当前最终构建形态。历史单引擎 `e_T6` 仅作回滚，不是默认交付。
引擎与插件按名字/版本/命名空间绑定；改插件不需要重编引擎，反复调试优先
做模块级编译。

## 8. 阶段 6 —— 板端离线复刻（run_engine 链，对拍权威）

`work_dirs/board_vectors` 推板为 `vec/mini`（81 帧 `in_XX`，每目录
manifest.tsv 列 name/dtype/dims/file）。离线链就是文件版递归推理：

```bash
# 感知链: 前帧 next_* 拷成后帧 prev_* (repro/mini_pipeline_v8.sh)
bash repro/mini_pipeline_v8.sh 0 80        # → vec/mini/outv8_XX (19 张量/帧)
# MP 链: 吃感知 dump + 外部维护 9 状态, 场景首帧(0,40)零复位
bash repro/mini_pipeline_mp.sh e_mp_q180q.engine \
  /usr/local/lib/libsparse_final_fpn_mapopt.so <感知SRC> <OUTM> 0 80 "0 40"
```

评估（本地）：

```bash
python deploy\eval\eval_t6_mini_v8.py                 # det/map 指标 (EVAL_ENG_DIR 可换目录)
python deploy\eval\eval_t6_mini_map.py --eng <dir> --art <outdir>   # map 口径
python deploy\eval\eval_mp_mini.py --eng <dir>        # EPA/L2/col 口径 (MP)
```

铁律：**递归状态链 f1+ 必然发散**（byid rel 0.57、top-300 重叠 30-40% 是正常
混沌底），逐张量 A/B 只用于 f0 与结构性错误；一切跨实现对比只看闭环
mAP/EPA。离线链（mpref）与节点闭环（m6fix）同源对拍 f0 plan 差 ≤0.5%。

## 9. 阶段 7 —— 闭环节点（交付运行形态）

源码 `deploy/board_src/prepost/`：`sp_filesrc`（NV12 图像源/模拟器）→ 共享内存总线
（seqlock + 槽位回收锁+fence，M1.5 纪律）→ `sp_modelnode`（前处理 preproc.cu
+ 三级引擎 + 状态递归 + 结果发布）→ `sp_result` v2 信箱（det+map CRC、
motion/plan/最终轨迹 append）→ `sp_resultmon`（读取解码打印）。

```bash
# 板端典型运行 (deploy/ops/m5_rerun.py legacy|split|mp 是全流程驱动)
/usr/local/bin/sp_filesrc m3 1600 900 5 /opt/m0/trt-dev/nv12_r0/manifest.jsonl \
  /opt/m0/trt-dev/nv12_r0 --fresh --wait-cons 1
DFA_V11_PLAN=hybrid /usr/local/bin/sp_modelnode m3 \
  /opt/m0/trt-dev/models/e_bb2_fpntrans_nocast.engine \
  /usr/local/lib/libsparse_final_fpn_mapopt.so /opt/m0/trt-dev/nv12_r0/manifest.jsonl <OUT> \
  --hd /opt/m0/trt-dev/models/e_hd_kpsplug_sampling.engine \
  --mp /opt/m0/trt-dev/models/e_mp_q180q.engine \
  --warmup 2 --frames 81 --img-from /opt/m0/trt-dev/vec/mini \
  --serial --graph --mailbox sp_result_m3 --cmd 2
/usr/local/bin/sp_resultmon sp_result_m3 --interval-ms 10 --wait-ms 60000
```

要点：bb2(k) 无状态产 col_feats [1,89760,256] f16 46MB D2D → e_hd 吃 8 递归
状态（dev[0]=dev[1] 单缓冲，场景首帧 k=0/40 用模板 D2D 复位）→ 9 感知张量
别名喂 e_mp + 9 MP 状态同约定。节点无运行时 cmd 源 → `--cmd` 默认 2 直行，
信箱携带完整 plan_cls/reg 供下游重选。当前门禁入口为
`deploy/ops/mprod_gate.py` + `deploy/ops/m10_eval_run.py`：闭环 det/map/EPA/
L2/collision 不劣化；模块级 A/B 只用于定位结构错误。

M7 双流实验（`--dual`，2026-10-03 定案）：bb2 独立流 ∥ hd+mp，精度无损
（det 0.4177 / map 0.7485 / EPA 0.6048/0.5023）但 iGPU SM 争用吞掉重叠
收益（23.16 vs 22.48fps），**交付维持单流**；开关保留，详见
OPTIMIZATION_SUMMARY 第十三轮。方法学：跨 run 的 bit 比对必然失败
（TRT tactic 非确定），判别新旧路径差异要用"当前二进制原模式重跑"做对照
（`_m7a_gate.py` / `_m7a_bit2.py` / `_m7a_cmp.py`）。

M8 设备池零拷贝实验（`--dma`，2026-10-03 定案，平台负结果）：iGPU 上
跨进程设备池三条标准路全部实测不可用——(a) cuMemCreate VMM 分配 + POSIX
fd 导出成功，但 `cuMemMap` invalid argument（primary context 就绪、尺寸按
granularity 2MB 对齐后仍失败；VMM 映射 dGPU-only）；(b) `cudaIpcGetMemHandle`
成功但跨进程 `cudaIpcOpenMemHandle` invalid argument（两个真实进程，
flags=0 与 lazy 均试）；(c) NvBufSurface 运行库/头文件不在本镜像（裸工业
版，无多媒体包）。因此 mapped-shm + cudaHostRegisterMapped（M1.5 交付机制）
就是 Orin iGPU 唯一跨进程零拷贝路径（unified DRAM，12.96 GB/s 基线已是
设备侧读带宽），**交付维持 mapped-shm**；`--dma` 开关与 fd 池代码
（sp_dmapool.h/.cpp、sp_bus v2 RingMeta dma 尾字段、claim_of/commit_dma）
留档为真实相机迁移点：JetPack 多媒体镜像上仅需把消费端 handle 类型
OpaqueFd→DmaBufFd（cudaExternalMemoryImportFd），池/fence/节点机制复用。
证据链：`deploy/board_src/prepost/probe_vmm.cu` / `probe_vmm2.cu`（板端
`nvcc -O2 -arch=sm_87 ... -lcuda`，驱动 `deploy/_m8_probe.py`）；
门禁 `_m8_gate.py`（base 模式 81 帧、pre p50=1.45ms、信箱 81 写全过；
RingMeta v2 双向 guard 生效——--dma 节点遇未注册池正确拒绝）。

### 9.1 M-PROD 量产运行形态（Phase A-D，2026-10-05/06 交付）

常驻运行不再手拉二进制，用 systemd 双单元 + `/etc/sp/m3.env`：

```bash
# 安装（unit×2 + env + tmpfiles + logrotate, 全程可逆 --uninstall）
set BOARD_HOST=..&& set BOARD_PASS=..&& python deploy\ops\prod_install.py m3
# 单元: sp-filesrc@m3 (发布) + sp-modelnode@m3 (三级链), Restart=on-failure
# SP_NODE_ARGS=--warmup 2 --graph --selftest --loop --frames 1000000 --no-dump
# SP_BB2_NAME=e_bb2_fpntrans_nocast.engine
# SP_HD_NAME=e_hd_kpsplug_sampling.engine / SP_MP_NAME=e_mp_q180q.engine
# SP_PLUGIN=/usr/local/lib/libsparse_final_fpn_mapopt.so
# DFA_V11_PLAN=hybrid (det warp / map block; 纯 warp 已否决)
```

精度变体：把 `SP_BB2_NAME` 改为 `e_bb2_resq.engine`，用同一 hybrid 插件
重标 golden（`--bb2 e_bb2_resq.engine --dfa-plan hybrid`）后再 restart；
回退改回 `e_bb2.engine` 并恢复 `golden/m3_pre_resq`。resq + hybrid 的
infer 比旧引擎 + hybrid 慢 ~2.22ms；det +0.62pt，但 map -0.15pt、MP ped
EPA -1.82pt、L2 +0.022，不是全指标无损，默认快线不启用。

- **看门狗**：节点内 20ms 线程，deadline=max(3×p50,2×p99,2s)，卡死
  FATAL code=13 不清理即退 → systemd 1s 拉起（热恢复实测 6.1-6.4s）；
- **开机自检**：`--selftest` 帧0金标容差+引擎/插件 md5 指纹（金标
  /opt/m0/trt-dev/golden/m3，0444）。**换引擎/插件必须重标**：
  `python deploy\ops\prod_golden.py gen --runs 10 --bb2 <engine> --hd <engine>
  --mp <engine> --plugin <so 路径> --dfa-plan hybrid`，旧
  金标自检走 FATAL 15 → StartLimit 熔断，重标后先 `reset-failed` 再
  start；
- **遥测 (C1)**：`/var/lib/sp/m3/telemetry.jsonl` 1Hz（env+分段
  p50/p99+温度时钟）；`frame_log.tsv` 每帧 16 列（尾部 3 列温度/时钟 +
  skip_lag/skip_wd）；`svc_ms` 自 2026-11-27 起 = acquire 返回→post 同步，
  旧日志需用 `svc-acq` 归一；
  `/usr/local/bin/sp_status m3 [--csv]` 一行全景（ring/信箱/双进程
  RSS/uptime/温度），浸泡采样器 `prod_soak.py` 即吃 --csv；
- **权限 (D)**：环/信箱 shm 0640、/run/sp 0750、UMask=0027、日志
  100M×5 轮转 + 启动 >100MB 截断；只管新建文件（升级现场旧文件保持
  旧权限直到重建）；
- **健康探针**：`sp_resultmon sp_result_m3 --wait-ms 3000` 看
  `v3 status=NOMINAL` + `last_valid` 前进（**活性看 last_valid/lage，
  不看 status**——死节点信箱冻结 NOMINAL）；
- **验收记录**：Phase A FT 4/4、Phase B FTB 3/3、精度 mproda-d 五连
  不回归、C2 浸泡报告见 OPTIMIZATION_SUMMARY 第十七轮。


## 10. 坑索引（每条详情见 AGENTS.md 对应小节 / OPTIMIZATION_SUMMARY"遇到的主要坑"）

| # | 坑 | 一句话修法 |
|---|---|---|
| 1 | mat4_inv 双坑（MESA 列主序+抄错项；解析式平移写进行 3） | 刚体解析式按扁平下标 3/7/11 写；numpy 二维验证过 ≠ C 一维写对，必须 1D 镜像复算 |
| 2 | 闭环 −10pt 这类"精度事故" | 元素/张量 A/B 对递归链无效（混沌底），只有闭环 mAP/EPA 是门禁 |
| 3 | 板端 TRT 8.6 NVRTC JIT 损坏（kps fp16 链） | 该层 --f32-names 保回 FP32；head 量化放弃的直接推手 |
| 4 | Myelin unrolled MM signal 7（无 QDQ 锚） | int8 图必须 qdq_onnx_rewrite 结构标准化 |
| 5 | MTQ quantize 翻 train() 污染 BN（0.2 rel_l2 假漂移） | 校准循环强制 eval + 恢复 BN 缓冲区 |
| 6 | nvcc 插件 undefined symbol: getPluginRegistry | -shared 必须配 -lnvinfer |
| 7 | 插件 getWorkspaceSize 烤进 plan（P3 最大坑） | workspace 大小运行时报告，勿在构造期定死 |
| 8 | 逐张量差 0.45 但 mAP 只差 0.0014 | 跨代对比只看 mAP；逐张量只定位结构性错误 |
| 9 | 板上脚本 CRLF 静默死 / marker touch 错目录 / paramiko PipeTimeout | heredoc 生成脚本；绝对路径 touch；括号孤儿 launch() |
| 10 | Windows cmd 多行 python -c 静默失败 | 一律 Write 临时 .py 再跑（本项目最高频坑） |
| 11 | dump 参考数据 provenance 不明被当真值 | 任何历史 dump 先用常量链哨兵验明正身 |
| 12 | 单引擎图 map −10.4pt | 全图编译 tactic 损伤，非量化；拆分链复活——不要再试整图 |
| 13 | cuMemCreate invalid argument | size 必须按 granularity 对齐（本板 2MB）；对齐后 create/export 通过，但 iGPU 上 cuMemMap 依然 invalid argument——VMM 映射 dGPU-only |
| 14 | iGPU 跨进程设备池全灭 | cudaIpcOpenMemHandle 与 cuMemMap 在 Orin iGPU 均 invalid argument；唯一零拷贝 = host mapped shm（即交付机制）；另：fork 子进程里 CUDA 调用静默失败（探针 IPC 段假象） |

## 11. 工件与数据清单（复刻时去哪找）

| 位置 | 内容 |
|---|---|
| `models/`（本地备份，不入库） | 最终三引擎与合并插件；md5 见 `docs/results/production_latency.json` |
| `work_dirs/sparsedrive_small_stage2/` | 全部 ONNX 图源、`*_rewrite_report.json`、build 日志 |
| `work_dirs/.../evaldata/` | mini 各口径引擎 dump：mini_sp2_81（PyTorch 81f）、mini_eng_v8（v8 权威）、mini_eng_v8r、mini_eng_sp、mini_mp_eng（离线 MP 权威）、mini_m3fix_81/m5fix_81/m6fix_mp（节点闭环门禁）、mini_sp32_mp（PyTorch MP 基准） |
| `work_dirs/preproc_ref/` | m3fix/m5fix（板端原始 fetch）、m6fix（节点 MP dump）、mpref（离线 MP 参考）、mpzero（状态零模板）、vecmeta（probe 输入对拍） |
| `deploy/artifacts/` | eval_*/summary+metrics（组级敏感度、skip 曲线、各代 mAP JSON） |
| 板 `/opt/m0/trt-dev/` | models/（引擎）、vec/（输入向量+dump）、repro/（链脚本）、m5fix_out（MP 源） |
| 板 `/usr/local/{bin,lib}` | onnx2engine2_new、run_engine(s)、sp_* 工具、libsparse_final_fpn_mapopt.so |
