#!/usr/bin/env python
"""Model-level benchmark (in-process, no gRPC). CPU-first matrix; GPU rows optional.

uv run nice -n 19 python scripts/benchmark_model.py --model-dir models/current \
   --configs torch-cpu,onnx-cpu,torch-cuda,torch-cuda-fp16,onnx-cuda,trt-fp16[,trt-fp32,openvino-cpu] \
   --imgsz 640,416,320 --batch 1,5 --threads 4 --warmup 5 --iters 30 --trials 3 \
   [--onnx-path optimized/model_640_int8.onnx --label int8] [--images <dir>] [--tag base_yolo26n]
Writes reports/model/<tag>_<timestamp>.json/.csv. Timing: forward = backend forward (CUDA-synchronized for torch);
e2e = letterbox + forward + decode/NMS. With --images, reports detection agreement vs the first config.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.model_server.backends import build_backend  # noqa: E402
from src.model_server.manifest import load_manifest  # noqa: E402


def load_images(d: str | None, n: int = 20):
    import cv2
    if d:
        fs = sorted(p for p in Path(d).rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))[:n]
    else:
        import ultralytics
        fs = sorted((Path(ultralytics.__file__).parent / "assets").glob("*.jpg"))
    return [cv2.imread(str(f)) for f in fs], [str(f) for f in fs]


def make(cfg: str, a, imgsz: int):
    cfg = {"trt-fp16": "onnx-trt-cuda-fp16", "trt-fp32": "onnx-trt-cuda"}.get(cfg, cfg)
    parts = cfg.split("-")
    if parts[:2] == ["onnx", "trt"]:
        parts = ["onnx-trt"] + parts[2:]
    kind, dev = parts[0], parts[1] if len(parts) > 1 else "cpu"
    half = "fp16" in parts
    kind = {"ort": "onnx"}.get(kind, kind)
    return build_backend(kind, a.model_dir, dev, half, threads=a.threads, imgsz=imgsz,
                         onnx_path=str(Path(a.model_dir) / a.onnx_path) if a.onnx_path else None)


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1]); x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i + 1e-9)


def agreement(ref, other, thr=0.5):
    """fraction of reference detections matched (same class, IoU>=thr) + mean |dconf|."""
    tot = hit = 0; dconf = []
    for (rb, rs, rc), (ob, os_, oc) in zip(ref, other):
        for b, s, c in zip(rb, rs, rc):
            tot += 1
            best = max(((iou(b, b2), s2) for b2, s2, c2 in zip(ob, os_, oc) if c2 == c), default=(0, 0))
            if best[0] >= thr:
                hit += 1; dconf.append(abs(float(s) - float(best[1])))
    return {"ref_dets": tot, "matched": hit, "recall_vs_ref": hit / tot if tot else None,
            "mean_abs_dconf": float(np.mean(dconf)) if dconf else None}


def gpu_mem():
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / 2**20
    except Exception:
        pass
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="models/current")
    ap.add_argument("--configs", default="torch-cpu,torch-cuda,torch-cuda-fp16,onnx-cpu,onnx-cuda")
    ap.add_argument("--imgsz", default="640")
    ap.add_argument("--batch", default="1,5")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--images", default=None)
    ap.add_argument("--onnx-path", default=None, help="relative to model-dir, e.g. optimized/model_640_int8.onnx")
    ap.add_argument("--label", default="")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out-dir", default=str(ROOT / "reports/model"))
    a = ap.parse_args()
    m = load_manifest(a.model_dir)
    imgs, names = load_images(a.images)
    tag = a.tag or m["model_id"]
    rows, preds = [], {}
    for imgsz in [int(x) for x in a.imgsz.split(",")]:
        for cfg in a.configs.split(","):
            try:
                be = make(cfg, a, imgsz)
            except Exception as e:  # record unavailable configs instead of failing the whole run
                rows.append({"config": cfg, "imgsz": imgsz, "error": str(e)}); print("SKIP", cfg, e); continue
            preds[(cfg, imgsz)] = [be.predict([im], 0.25, 0.7)[0][0] for im in imgs]
            for bs in [int(x) for x in a.batch.split(",")]:
                batch = [imgs[i % len(imgs)] for i in range(bs)]
                for _ in range(a.warmup):
                    be.predict(batch, 0.25, 0.7)
                trial_stats = []
                fw, e2e = [], []
                for t in range(a.trials):
                    tw, te = [], []
                    t_start = time.perf_counter()
                    for _ in range(a.iters):
                        t0 = time.perf_counter()
                        _, f_ms, _ = be.predict(batch, 0.25, 0.7)
                        te.append((time.perf_counter() - t0) * 1000); tw.append(f_ms)
                    wall = time.perf_counter() - t_start
                    trial_stats.append(a.iters * bs / wall)
                    fw += tw; e2e += te
                r = {"config": cfg, "label": a.label, "runtime": be.runtime, "imgsz": imgsz, "batch": bs,
                     "threads": a.threads, "iters": a.iters, "trials": a.trials,
                     "forward_p50_ms": float(np.percentile(fw, 50)), "forward_p95_ms": float(np.percentile(fw, 95)),
                     "e2e_p50_ms": float(np.percentile(e2e, 50)), "e2e_p95_ms": float(np.percentile(e2e, 95)),
                     "throughput_img_s_mean": float(np.mean(trial_stats)),
                     "throughput_img_s_std": float(np.std(trial_stats)), "gpu_max_alloc_mib": gpu_mem()}
                rows.append(r); print(json.dumps(r))
            del be
    ref = next(iter(preds), None)
    agree = {f"{k[0]}@{k[1]}": agreement(preds[ref], v) for k, v in preds.items() if k != ref} if ref else {}
    files = {p.name: p.stat().st_size for p in Path(a.model_dir).resolve().rglob("*")
             if p.suffix in (".pt", ".onnx", ".xml", ".bin", ".engine")}
    env = {"python": platform.python_version(), "machine": platform.machine(), "cpu": platform.processor(),
           "nproc": os.cpu_count(), "model_id": m["model_id"], "model_version": m["model_version"],
           "is_base_coco": "coco-base" in m["model_id"]}
    try:
        import onnxruntime, torch, ultralytics
        env.update(onnxruntime=onnxruntime.__version__, torch=torch.__version__, ultralytics=ultralytics.__version__,
                   cuda=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except Exception:
        pass
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    base = out / f"{tag}_{ts}"
    base.with_suffix(".json").write_text(json.dumps({"env": env, "images": names, "rows": rows,
                                                    "agreement_vs_ref": {"ref": f"{ref[0]}@{ref[1]}" if ref else None, **agree},
                                                    "file_sizes_bytes": files}, indent=2))
    keys = sorted({k for r in rows for k in r})
    with open(base.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
    print("wrote", base.with_suffix(".json"), base.with_suffix(".csv"))


if __name__ == "__main__":
    main()
