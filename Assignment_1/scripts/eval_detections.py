#!/usr/bin/env python
"""mAP50 / mAP50-95 of a model-server backend on a YOLO-format split (images/ + labels/), using the SAME
preprocessing/decoding as the gRPC server. Lets ORT/TRT/one2one paths be scored like `ultralytics val`.

uv run python scripts/eval_detections.py --model-dir models/current --split models/current/test_subset \
    --configs onnx-cuda,trt-fp16 [--onnx-path optimized/model_640.onnx] --out reports/model/x.json
"""
import argparse, json, sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from benchmark_model import make  # noqa: E402
from src.model_server.preprocess import reverse_boxes  # noqa: E402
from ultralytics.utils.metrics import ap_per_class, box_iou  # noqa: E402


def labels(p, w, h):
    if not p.exists():
        return np.zeros((0, 5))
    a = np.loadtxt(p, ndmin=2)[:, :5]
    c, xc, yc, bw, bh = a.T
    return np.stack([c, (xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h], 1)


def evaluate(be, split, conf=0.001, iou=0.7):
    iouv = torch.linspace(0.5, 0.95, 10); stats = []
    for f in sorted((split / "images").iterdir()):
        im = cv2.imread(str(f)); h, w = im.shape[:2]
        gt = torch.tensor(labels(split / "labels" / (f.stem + ".txt"), w, h), dtype=torch.float32)
        d, _, m = be.predict([im], conf, iou); bx, s, c = d[0]
        pb = torch.tensor(reverse_boxes(bx, *m[0], w, h)); s = torch.tensor(s, dtype=torch.float32); c = torch.tensor(c, dtype=torch.float32)
        correct = torch.zeros(len(pb), 10, dtype=torch.bool)
        if len(gt) and len(pb):
            ious = box_iou(gt[:, 1:], pb) * (gt[:, :1] == c[None])
            for k, t in enumerate(iouv):
                x = torch.nonzero(ious >= t)
                if len(x):
                    mt = torch.cat([x, ious[x[:, 0], x[:, 1]][:, None]], 1).numpy()
                    mt = mt[mt[:, 2].argsort()[::-1]]; mt = mt[np.unique(mt[:, 1], return_index=True)[1]]
                    mt = mt[mt[:, 2].argsort()[::-1]]; mt = mt[np.unique(mt[:, 0], return_index=True)[1]]
                    correct[mt[:, 1].astype(int), k] = True
        stats.append((correct.numpy(), s.numpy(), c.numpy(), gt[:, 0].numpy()))
    tp, sc, pc, tc = (np.concatenate(x, 0) for x in zip(*stats))
    r = ap_per_class(tp, sc, pc, tc, names=dict(enumerate(be.class_names)))
    p, rcl, ap = r[2], r[3], r[5]
    return {"runtime": be.runtime, "mAP50": float(ap[:, 0].mean()), "mAP50_95": float(ap.mean()), "precision": float(p.mean()),
            "recall": float(rcl.mean()), "per_class_AP50": {be.class_names[int(k)]: float(v) for k, v in zip(r[6], ap[:, 0])}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="models/current"); ap.add_argument("--split", required=True)
    ap.add_argument("--configs", default="onnx-cuda"); ap.add_argument("--onnx-path", default=None)
    ap.add_argument("--threads", type=int, default=0); ap.add_argument("--label", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(); res = {}
    for cfg in a.configs.split(","):
        r = evaluate(make(cfg, a, 0), Path(a.split)); r["onnx_path"] = a.onnx_path; res[f"{cfg}{a.label}"] = r; print(cfg, json.dumps(r))
    out = Path(a.out); prev = json.loads(out.read_text()) if out.exists() else {}
    prev.update(res); out.write_text(json.dumps(prev, indent=1))


if __name__ == "__main__":
    main()
