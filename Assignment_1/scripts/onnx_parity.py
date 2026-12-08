#!/usr/bin/env python
"""ONNX vs PyTorch parity on a held-out image folder (counts + class-aware IoU matching, original-pixel coords).

uv run python scripts/onnx_parity.py --model-dir models/current --images <dir> [--onnx best.onnx] [--conf 0.25] [--device cpu]
Compares, with IDENTICAL letterbox preprocessing (square 640): torch backend (end2end head) vs ONNX backend.
Also compares Ultralytics `YOLO.predict` (rect/minimal-padding letterbox) vs the ONNX backend, to show the effect of
preprocessing differences on a naive comparison. Writes reports/model/onnx_parity_<tag>_<ts>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.model_server.backends import OnnxBackend, TorchBackend  # noqa: E402
from src.model_server.preprocess import reverse_boxes  # noqa: E402


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1]); x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    i = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i + 1e-9)


def match(A, B, thr=0.5):
    """greedy class-aware matching, A/B = list of (box, score, cls). Returns matched pairs + unmatched counts."""
    used, pairs = set(), []
    for ia in np.argsort([-s for _, s, _ in A]):
        ba, sa, ca = A[ia]
        best, bj = 0.0, -1
        for j, (bb, sb, cb) in enumerate(B):
            if j in used or cb != ca:
                continue
            v = iou(ba, bb)
            if v > best:
                best, bj = v, j
        if bj >= 0 and best >= thr:
            used.add(bj); pairs.append((ia, bj, best))
    return pairs, len(A) - len(pairs), len(B) - len(used)


def summarize(name, ra, rb):
    same = n_pairs = ua = ub = 0
    ious, dconf, dbox = [], [], []
    for A, B in zip(ra, rb):
        same += len(A) == len(B)
        pairs, a_un, b_un = match(A, B)
        ua += a_un; ub += b_un; n_pairs += len(pairs)
        for ia, jb, v in pairs:
            ious.append(v); dconf.append(abs(A[ia][1] - B[jb][1]))
            dbox.append(float(np.max(np.abs(np.asarray(A[ia][0]) - np.asarray(B[jb][0])))))
    n = len(ra)
    tot_a = sum(len(x) for x in ra)
    return {"comparison": name, "images": n, "same_count_rate": same / n, "dets_a": tot_a, "dets_b": sum(len(x) for x in rb),
            "matched": n_pairs, "unmatched_a": ua, "unmatched_b": ub, "match_rate_vs_a": n_pairs / tot_a if tot_a else None,
            "mean_iou_matched": float(np.mean(ious)) if ious else None, "min_iou_matched": float(np.min(ious)) if ious else None,
            "mean_abs_dconf": float(np.mean(dconf)) if dconf else None,
            "max_matched_box_diff_px": float(np.max(dbox)) if dbox else None}


def run_backend(b, imgs, conf):
    out = []
    for im in imgs:
        (bx, sc, cl), _, metas = None, None, None
        dets, _, metas = b.predict([im], conf, 0.7)
        bx, sc, cl = dets[0]
        ob = reverse_boxes(bx, *metas[0], im.shape[1], im.shape[0])
        out.append([(ob[i].tolist(), float(sc[i]), int(cl[i])) for i in range(len(sc))])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="models/current")
    ap.add_argument("--images", required=True)
    ap.add_argument("--onnx", default=None, help="ONNX path relative to model-dir (default manifest best_onnx)")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tag", default="rice")
    a = ap.parse_args()
    fs = sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    imgs = [cv2.imread(str(f)) for f in fs]
    tb = TorchBackend(a.model_dir, a.device)
    ob = OnnxBackend(a.model_dir, a.device, onnx_path=str(Path(a.model_dir) / a.onnx) if a.onnx else None)
    out_shape = ob.sess.get_outputs()[0].shape
    rt = run_backend(tb, imgs, a.conf)
    ro = run_backend(ob, imgs, a.conf)
    from ultralytics import YOLO
    y = YOLO(str(Path(a.model_dir) / "best.pt"))
    ru = []
    for im in imgs:
        r = y.predict(im, conf=a.conf, device=a.device, verbose=False)[0]
        ru.append([(b.tolist(), float(s), int(c)) for b, s, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy())])
    # naive index-wise comparison (no matching) like a simple "same order" check, to show its pitfalls
    naive = []
    for A, B in zip(ru, ro):
        for (ba, _, _), (bb, _, _) in zip(A, B):
            naive.append(float(np.max(np.abs(np.asarray(ba) - np.asarray(bb)))))
    res = {"model_dir": str(Path(a.model_dir).resolve()), "onnx": a.onnx or "manifest best_onnx", "onnx_output_shape": out_shape,
           "conf": a.conf, "device": a.device, "images_dir": a.images,
           "results": [summarize("torch_backend(same letterbox) vs onnx_backend", rt, ro),
                       summarize("ultralytics_predict(rect letterbox) vs onnx_backend", ru, ro),
                       summarize("ultralytics_predict vs torch_backend", ru, rt)],
           "naive_indexwise_max_box_diff_px_ultralytics_vs_onnx": max(naive) if naive else None}
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    p = ROOT / "reports/model" / f"onnx_parity_{a.tag}_{ts}.json"
    p.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2)); print("wrote", p)


if __name__ == "__main__":
    main()
