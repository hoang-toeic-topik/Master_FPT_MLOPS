#!/usr/bin/env python
"""Write manifest.json for a directory with weights (used for the base COCO model; Colab writes its own).

uv run python scripts/make_manifest.py --dir models/base --model-id yolo26n-coco-base --version ultralytics-8.4 \
    --best-pt yolo26n.pt --best-onnx yolo26n.onnx
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.model_server.manifest import sha256_file  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True); ap.add_argument("--model-id", required=True)
    ap.add_argument("--version", required=True); ap.add_argument("--best-pt", required=True)
    ap.add_argument("--best-onnx"); ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    d = Path(a.dir)
    from ultralytics import YOLO
    y = YOLO(str(d / a.best_pt))
    files = {"best_pt": {"path": a.best_pt, "sha256": sha256_file(d / a.best_pt), "bytes": (d / a.best_pt).stat().st_size}}
    if a.best_onnx and (d / a.best_onnx).exists():
        files["best_onnx"] = {"path": a.best_onnx, "sha256": sha256_file(d / a.best_onnx), "bytes": (d / a.best_onnx).stat().st_size}
    m = {"model_id": a.model_id, "model_version": a.version, "architecture": "yolo26n",
         "base_weights": "yolo26n.pt (Ultralytics official)", "class_names": [y.names[i] for i in sorted(y.names)],
         "input_size": a.imgsz, "stride": 32,
         "preprocessing": {"letterbox": True, "color": "RGB", "scale": "1/255", "layout": "NCHW", "pad_value": 114},
         "output_format": {"onnx_output": "output0", "shape": ["batch", "4+nc", "anchors"], "box": "cxcywh letterbox px",
                           "nms_embedded": False,
                           "note": "default Ultralytics 8.4.229 export disables the YOLO26 one2one head unless nms=False is passed; server handles both (B,4+nc,A) and (B,300,6)"},
         "files": files, "notes": a.note}
    (d / "manifest.json").write_text(json.dumps(m, indent=2))
    print(f"wrote {d/'manifest.json'} ({len(m['class_names'])} classes)")


if __name__ == "__main__":
    main()
