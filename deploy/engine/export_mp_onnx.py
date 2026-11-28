# -*- coding: utf-8 -*-
"""Export the motion+planning head as a SECOND-STAGE ONNX (v5_mp.onnx) that
consumes e_T6 outputs: det/logits+features, map/logits+features and
ego_feature_map. Two graphs are produced (same trick as export_v5):
  v5_mp_first.onnx  (scene-first frame: initializes the history queue)
  v5_mp.onnx        (subsequent frames)
The board chain uses the temporal graph. `--core-n` keeps the external
900-row state ABI but prunes per-query work and the matching four-frame K/V;
`--quant qkv` enables W8A8 only on attention QKV/O projections. Board builds
use `--fp16`, or `--int8 --fp16` for the selective-QKV graph.

Run with sparsedrive_deploy env python.
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(ROOT)
sys.path.append(os.path.join(ROOT, "deploy", "eval"))
os.chdir(ROOT)

from mmcv import Config  # noqa: E402
from mmcv.runner import load_checkpoint  # noqa: E402
from mmdet.models import build_detector  # noqa: E402

import projects.mmdet3d_plugin  # noqa: E402,F401

CKPT = os.path.join(ROOT, "ckpt", "sparsedrive_stage2.pth")
N_DET, N_MAP, Q, DIM = 900, 100, 4, 256

IN_NAMES = [
    "det_cls", "det_bbox", "det_feat", "det_anchor_embed", "det_instance_id",
    "map_cls", "map_feat", "map_anchor_embed", "ego_feature_map",
    "t_matrix",
    "history_instance_feature", "history_anchor", "history_period",
    "prev_instance_id", "prev_confidence",
    "history_ego_feature", "history_ego_anchor", "history_ego_period",
    "prev_ego_status",
]
OUT_NAMES = [
    "motion_cls", "motion_reg", "plan_cls", "plan_reg", "plan_status",
    "next_history_instance_feature", "next_history_anchor",
    "next_history_period", "next_prev_instance_id", "next_prev_confidence",
    "next_history_ego_feature", "next_history_ego_anchor",
    "next_history_ego_period", "next_prev_ego_status",
]


class MPWrapper(nn.Module):
    """Tensor-only forward; is_first_frame is a python attr (two exports)."""

    def __init__(self, model, core_n=None):
        super().__init__()
        self.head = model.head.motion_plan_head
        self.anchor_encoder = model.head.det_head.anchor_encoder
        self.anchor_handler = model.head.det_head.instance_bank.anchor_handler
        self.is_first_frame = False
        self.core_n = core_n

    @staticmethod
    def _gather_rows(x, index):
        return x.index_select(1, index)

    @staticmethod
    def _scatter_rows(base, selected, index):
        return torch.index_copy(base, 1, index, selected)

    def forward(self, det_cls, det_bbox, det_feat, det_anchor_embed,
                det_instance_id, map_cls, map_feat, map_anchor_embed,
                ego_feature_map, t_matrix,
                history_instance_feature, history_anchor, history_period,
                prev_instance_id, prev_confidence,
                history_ego_feature, history_ego_anchor, history_ego_period,
                prev_ego_status):
        if self.core_n is not None and det_cls.shape[0] != 1:
            raise ValueError("query-only MP export currently requires batch=1")
        selected = None
        query_indices = None
        if self.core_n is not None:
            # core_n must cover every detection consumed by motion evaluation
            # (conf >= 0.2) and planning collision rescoring (conf >= 0.5).
            # mp_query_prune_recursive_probe.py enforces this on real frames.
            scores = det_cls.sigmoid().amax(dim=-1)
            selected = torch.topk(scores, self.core_n, dim=-1, largest=True,
                                  sorted=True).indices[0]
            ego_index = torch.full((1,), det_cls.shape[1], dtype=selected.dtype,
                                   device=selected.device)
            query_indices = torch.cat([selected.unsqueeze(0), ego_index.unsqueeze(0)], dim=1)

        m_cls, m_reg, p_cls, p_reg, p_status, ns, _tf, _ta = \
            self.head.forward_onnx(
                det_feat, det_anchor_embed, det_cls.sigmoid(), det_bbox,
                det_instance_id, map_feat, map_anchor_embed, map_cls.sigmoid(),
                ego_feature_map, self.anchor_encoder, self.anchor_handler,
                torch.ones(det_cls.shape[0], dtype=torch.bool,
                           device=det_cls.device),
                self.is_first_frame,
                T_temp2cur=t_matrix,
                history_instance_feature=history_instance_feature,
                history_anchor=history_anchor,
                history_period=history_period,
                prev_instance_id=prev_instance_id,
                prev_confidence=prev_confidence,
                history_ego_feature=history_ego_feature,
                history_ego_anchor=history_ego_anchor,
                history_ego_period=history_ego_period,
                prev_ego_status=prev_ego_status,
                query_indices=query_indices)

        if self.core_n is None:
            full_m_cls, full_m_reg = m_cls[-1], m_reg[-1]
        else:
            full_m_cls = torch.full(
                (det_cls.shape[0], det_cls.shape[1], m_cls[-1].shape[-1]),
                -1.0e9, dtype=m_cls[-1].dtype, device=m_cls[-1].device)
            full_m_reg = torch.zeros(
                (det_cls.shape[0], det_cls.shape[1]) + tuple(m_reg[-1].shape[2:]),
                dtype=m_reg[-1].dtype, device=m_reg[-1].device)
            full_m_cls = self._scatter_rows(full_m_cls, m_cls[-1], selected)
            full_m_reg = self._scatter_rows(full_m_reg, m_reg[-1], selected)

        full_hist_f, full_hist_a = ns["history_instance_feature"], ns["history_anchor"]
        full_hist_p, full_prev_id = ns["history_period"], ns["prev_instance_id"]
        full_prev_conf = ns["prev_confidence"]

        return (
            full_m_cls, full_m_reg, p_cls[-1], p_reg[-1], p_status[-1],
            full_hist_f, full_hist_a, full_hist_p, full_prev_id,
            full_prev_conf, ns["history_ego_feature"],
            ns["history_ego_anchor"], ns["history_ego_period"],
            ns["prev_ego_status"],
        )


def build_model():
    cfg = Config.fromfile("projects/configs/sparsedrive_small_stage2.py")
    if cfg.get("custom_imports", None):
        from mmcv.utils import import_modules_from_strings
        import_modules_from_strings(**cfg["custom_imports"])
    cfg.task_config["with_det"] = True
    cfg.task_config["with_map"] = True
    cfg.task_config["with_motion_plan"] = True
    cfg.model.head.task_config = cfg.task_config
    model = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
    load_checkpoint(model, CKPT, map_location="cpu")
    from flashmha_qkv import pack_to_linears
    n_attn = pack_to_linears(model)
    model.cuda().eval()
    print("packed FlashMHA:", n_attn)
    return model


def dummy(first):
    dev = "cuda"
    hist_f = torch.randn(1, N_DET, Q, DIM, device=dev) if not first else \
        torch.zeros(1, N_DET, Q, DIM, device=dev)
    hist_a = torch.randn(1, N_DET, Q, 11, device=dev) if not first else \
        torch.zeros(1, N_DET, Q, 11, device=dev)
    return (
        torch.randn(1, N_DET, 10, device=dev),
        torch.randn(1, N_DET, 11, device=dev),
        torch.randn(1, N_DET, DIM, device=dev),
        torch.randn(1, N_DET, DIM, device=dev),
        torch.randint(0, 100, (1, N_DET), dtype=torch.int32, device=dev),
        torch.randn(1, N_MAP, 3, device=dev),
        torch.randn(1, N_MAP, DIM, device=dev),
        torch.randn(1, N_MAP, DIM, device=dev),
        torch.randn(1, 256, 8, 22, device=dev),
        torch.eye(4, device=dev).unsqueeze(0),
        hist_f, hist_a,
        torch.randint(1, 5, (1, N_DET), dtype=torch.int32, device=dev),
        torch.randint(0, 100, (1, N_DET), dtype=torch.int32, device=dev),
        torch.rand(1, N_DET, device=dev),
        torch.randn(1, 1, Q, DIM, device=dev),
        torch.randn(1, 1, Q, 11, device=dev),
        torch.randint(1, 5, (1, 1), dtype=torch.int32, device=dev),
        torch.randn(1, 1, 10, device=dev),
    )


def build_calib_inputs(root, n_samples):
    """Reconstruct real MP input tuples from the FP32 mini dump."""
    names = [
        ("det_cls", (900, 10), np.float32),
        ("det_bbox", (900, 11), np.float32),
        ("det_feat", (900, 256), np.float32),
        ("det_anchor_embed", (900, 256), np.float32),
        ("det_instance_id", (900,), np.int32),
        ("map_cls", (100, 3), np.float32),
        ("map_feat", (100, 256), np.float32),
        ("map_anchor_embed", (100, 256), np.float32),
        ("ego_feature_map", (256, 8, 22), np.float32),
        ("t_matrix", (4, 4), np.float32),
    ]
    state_specs = [
        ("history_instance_feature", (900, 4, 256), np.float32),
        ("history_anchor", (900, 4, 11), np.float32),
        ("history_period", (900,), np.int32),
        ("prev_instance_id", (900,), np.int32),
        ("prev_confidence", (900,), np.float32),
        ("history_ego_feature", (1, 4, 256), np.float32),
        ("history_ego_anchor", (1, 4, 11), np.float32),
        ("history_ego_period", (1,), np.int32),
        ("prev_ego_status", (1, 10), np.float32),
    ]

    def load(frame, name, shape, dtype):
        file_name = "det_id" if name == "det_instance_id" else name
        a = np.fromfile(os.path.join(root, "out_%02d" % frame, file_name + ".bin"),
                        dtype=dtype)
        if a.size != int(np.prod(shape)):
            raise RuntimeError("%s frame %d size %d != %d" %
                               (name, frame, a.size, int(np.prod(shape))))
        return a.reshape(shape)

    inputs = []
    for k in range(n_samples):
        cur = []
        for name, shape, dtype in names:
            cur.append(torch.from_numpy(load(k, name, shape, dtype)).unsqueeze(0).cuda())
        states = []
        for name, shape, dtype in state_specs:
            if k == 0 or k == 40:
                a = np.zeros(shape, dtype=dtype)
                if name == "prev_instance_id":
                    a.fill(-1)
            else:
                a = load(k - 1, name, shape, dtype)
            states.append(torch.from_numpy(a).unsqueeze(0).cuda())
        inputs.append(tuple(cur + states))
    return inputs


def qkv_qcfg():
    """Enable W8A8 only on the 36 MP QKV/O Linear modules."""
    qcfg = {"quant_cfg": {"default": {"enable": False}}, "algorithm": "max"}
    for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
        base = "head.layers.*.attn.%s" % proj
        qcfg["quant_cfg"][base + ".weight_quantizer"] = {
            "num_bits": 8, "axis": 0, "enable": True}
        qcfg["quant_cfg"][base + ".input_quantizer"] = {
            "num_bits": 8, "axis": None, "enable": True}
        qcfg["quant_cfg"][base + ".output_quantizer"] = {
            "num_bits": 8, "axis": None, "enable": True}
    return qcfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(
        ROOT, "work_dirs", "sparsedrive_small_stage2", "v5_mp.onnx"))
    ap.add_argument("--n-det", type=int, default=900,
                    help="number of detection queries/candidates (default: 900)")
    ap.add_argument("--temporal-only", action="store_true",
                    help="export only the subsequent-frame graph")
    ap.add_argument("--attn-fp32", action="store_true",
                    help="export attention QK/PV in FP32 instead of FP16")
    ap.add_argument("--core-n", type=int, default=None,
                    help="internal pruned det query count; external ABI stays 900")
    ap.add_argument("--quant", choices=["none", "qkv"], default="none")
    ap.add_argument("--calib-root", default=os.path.join(
        ROOT, "work_dirs", "sparsedrive_small_stage2", "evaldata", "mini_sp32_mp"))
    ap.add_argument("--calib-samples", type=int, default=16)
    args = ap.parse_args()
    if args.n_det < 50:
        ap.error("--n-det must be at least the internal top-50 KV size")
    if args.quant == "qkv" and args.n_det != 900:
        ap.error("--quant qkv currently uses the full 900-row calibration dump")
    if args.core_n is not None and not 50 <= args.core_n < args.n_det:
        ap.error("--core-n must be in [50, n-det)")
    global N_DET
    N_DET = args.n_det

    model = build_model()
    from projects.mmdet3d_plugin.models.attention import FlashAttention

    def _fp16_export_forward(self, q, k, v, causal=False,
                             key_padding_mask=None):
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        scale = self.softmax_scale if self.softmax_scale is not None \
            else q.size(-1) ** -0.5
        q16, k16, v16 = q.half(), k.half(), v.half()
        w = torch.matmul(q16, k16.transpose(-2, -1)) * scale
        if key_padding_mask is not None:
            m = key_padding_mask.unsqueeze(1).unsqueeze(1).bool()
            w = w.masked_fill(m, float("-inf"))
        w = torch.softmax(w.float(), dim=-1)
        out = torch.matmul(w.half(), v16)
        return out.transpose(1, 2).contiguous().float(), None

    def _fp32_export_forward(self, q, k, v, causal=False,
                             key_padding_mask=None):
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        scale = self.softmax_scale if self.softmax_scale is not None \
            else q.size(-1) ** -0.5
        w = torch.matmul(q, k.transpose(-2, -1)) * scale
        if key_padding_mask is not None:
            m = key_padding_mask.unsqueeze(1).unsqueeze(1).bool()
            w = w.masked_fill(m, float("-inf"))
        w = torch.softmax(w, dim=-1)
        out = torch.matmul(w, v)
        return out.transpose(1, 2).contiguous(), None

    FlashAttention.forward = _fp32_export_forward if args.attn_fp32 \
        else _fp16_export_forward

    wrapper = MPWrapper(model, core_n=args.core_n)
    if args.quant == "qkv":
        import modelopt.torch.quantization as mtq
        from export_quant_onnx import _enable_traceable_fake_quant
        _enable_traceable_fake_quant()
        calib_inputs = build_calib_inputs(args.calib_root, args.calib_samples)

        def calib(m):
            m.eval()
            with torch.no_grad():
                for x in calib_inputs:
                    m(*x)

        mtq.quantize(wrapper, qkv_qcfg(), calib)
        wrapper.cuda().eval()
        enabled = [name for name, mod in wrapper.named_modules()
                   if hasattr(mod, "is_enabled") and mod.is_enabled]
        print("QKV/O quantizers enabled:", len(enabled), flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    cases = [(False, "")] if args.temporal_only else [(True, "_first"), (False, "")]
    for first, suffix in cases:
        wrapper.is_first_frame = first
        out_path = args.out.replace(".onnx", "%s.onnx" % suffix)
        print("exporting", out_path, flush=True)
        with torch.no_grad():
            torch.onnx.export(
                wrapper, dummy(first), out_path,
                input_names=IN_NAMES, output_names=OUT_NAMES,
                opset_version=13, do_constant_folding=False)
        from export_quant_onnx import simplify_onnx
        simplify_onnx(out_path)
    print("MP_EXPORT_DONE")


if __name__ == "__main__":
    main()
