# -*- coding: utf-8 -*-
"""Recursive 81-frame numerical parity for MP query-only pruning.

Fails if any detection used by motion evaluation (conf >= 0.2) or planning
collision rescoring (conf >= 0.5) falls outside the selected query set.
"""
import argparse
import os

import torch

from export_mp_onnx import build_model, build_calib_inputs, MPWrapper, OUT_NAMES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--core-n", type=int, default=300)
    ap.add_argument("--frames", type=int, default=81)
    args = ap.parse_args()
    model = build_model()
    from projects.mmdet3d_plugin.models.attention import FlashAttention

    def attn16(self, q, k, v, causal=False, key_padding_mask=None):
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        scale = self.softmax_scale if self.softmax_scale is not None else q.size(-1) ** -0.5
        w = torch.matmul(q.half(), k.half().transpose(-2, -1)) * scale
        if key_padding_mask is not None:
            m = key_padding_mask.unsqueeze(1).unsqueeze(1).bool()
            w = w.masked_fill(m, float("-inf"))
        w = torch.softmax(w.float(), dim=-1)
        return torch.matmul(w.half(), v.half()).transpose(1, 2).contiguous().float(), None

    FlashAttention.forward = attn16
    root = os.path.join(os.getcwd(), "work_dirs", "sparsedrive_small_stage2",
                        "evaldata", "mini_sp32_mp")
    tuples = build_calib_inputs(root, args.frames)
    full = MPWrapper(model)
    pruned = MPWrapper(model, core_n=args.core_n)
    full.is_first_frame = pruned.is_first_frame = False
    initial_state = tuples[0][10:]
    state_full = state_pruned = None
    worst = {name: 0.0 for name in OUT_NAMES}
    worst_frame = {name: -1 for name in OUT_NAMES}
    max_motion_detections = 0
    max_rescore_detections = 0
    with torch.no_grad():
        for k, item in enumerate(tuples):
            if k in (0, 40):
                state_full = state_pruned = initial_state
            current = item[:10]
            a = full(*(current + state_full))
            b = pruned(*(current + state_pruned))
            scores = current[0].sigmoid().amax(dim=-1)
            selected = torch.topk(scores, args.core_n, dim=-1).indices
            selected_mask = torch.zeros_like(scores, dtype=torch.bool)
            selected_mask.scatter_(1, selected, True)
            # PlanningDecoder.rescore consumes every detection with confidence
            # >= 0.5.  An omitted row would be a synthetic stationary box and
            # could change plan scores even when all selected rows match.
            omitted_motion = (scores >= 0.2) & ~selected_mask
            if omitted_motion.any():
                frame = omitted_motion.nonzero()[0].tolist()
                raise RuntimeError(
                    f"frame {k}: query-only pruning omitted motion-evaluation "
                    f"detections at {frame}; increase --core-n")
            omitted_rescore = (scores >= 0.5) & ~selected_mask
            if omitted_rescore.any():
                frame = omitted_rescore.nonzero()[0].tolist()
                raise RuntimeError(
                    f"frame {k}: query-only pruning omitted collision-rescore "
                    f"detections at {frame}; increase --core-n")
            max_motion_detections = max(
                max_motion_detections, int((scores >= 0.2).sum().item()))
            max_rescore_detections = max(
                max_rescore_detections, int((scores >= 0.5).sum().item()))
            for name, x, y in zip(OUT_NAMES, a, b):
                x, y = x.float(), y.float()
                if name in ("motion_cls", "motion_reg"):
                    idx = selected
                    while idx.dim() < x.dim():
                        idx = idx.unsqueeze(-1)
                    x, y = x.gather(1, idx), y.gather(1, idx)
                rel = ((x - y).norm() / x.norm().clamp_min(1e-9)).item()
                if rel > worst[name]:
                    worst[name] = rel
                    worst_frame[name] = k
            state_full, state_pruned = a[5:], b[5:]
            if (k + 1) % 20 == 0:
                print("frame", k + 1, "worst_motion_reg", worst["motion_reg"], flush=True)
    print("max motion-evaluation detections (conf >= 0.2):",
          max_motion_detections, "core_n:", args.core_n)
    print("max collision-rescore detections (conf >= 0.5):",
          max_rescore_detections, "core_n:", args.core_n)
    print("worst relative-L2 over", args.frames, "frames")
    for name in OUT_NAMES:
        print("%-32s %.9g @ frame %d" % (name, worst[name], worst_frame[name]))


if __name__ == "__main__":
    main()
