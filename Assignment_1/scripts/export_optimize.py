#!/usr/bin/env python
"""Export/optimize a bundle's best.pt: ONNX (dynamic batch+HW), FP16 ONNX, ORT INT8 static, OpenVINO IR (+INT8 NNCF).

uv run python scripts/export_optimize.py --model-dir models/current --formats onnx,onnx_int8 \
    --calib-images <dir NOT overlapping test> [--imgsz 640] [--e2e]
Outputs go to <model-dir>/optimized/. --e2e exports the NMS-free one2one head (nms=False) -> output (B,300,6).
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.model_server.manifest import load_manifest, resolve_file, sha256_file  # noqa: E402
from src.model_server.preprocess import letterbox, to_chw_batch  # noqa: E402


def calib_batches(img_dir: str, imgsz: int, n: int = 64):
    import cv2
    files = sorted([p for p in Path(img_dir).rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")])[:n]
    if not files:
        raise SystemExit(f"no calibration images in {img_dir}")
    for f in files:
        yield to_chw_batch([letterbox(cv2.imread(str(f)), imgsz)[0]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--formats", default="onnx", help="comma list: onnx,onnx_fp16,onnx_int8,openvino,openvino_int8,engine")
    ap.add_argument("--imgsz", type=int, default=0)
    ap.add_argument("--calib-images", default=None, help="calibration images (keep separate from test split)")
    ap.add_argument("--e2e", action="store_true", help="export NMS-free one2one head (nms=False)")
    a = ap.parse_args()
    from ultralytics import YOLO
    d = Path(a.model_dir)
    m = load_manifest(d)
    imgsz = a.imgsz or m["input_size"]
    out = d / "optimized"
    out.mkdir(exist_ok=True)
    # Export from a temp copy: Ultralytics writes <stem>.onnx next to the .pt, which would overwrite the bundle's best.onnx.
    import tempfile
    tmpd = Path(tempfile.mkdtemp(prefix="export_"))
    pt = tmpd / "model.pt"
    shutil.copy2(resolve_file(d, m, "best_pt"), pt)
    fm = [f.strip() for f in a.formats.split(",")]
    kw = {"nms": False} if a.e2e else {}
    tag = f"{imgsz}{'_e2e' if a.e2e else ''}"
    onnx_p = out / f"model_{tag}.onnx"
    if any(f.startswith("onnx") for f in fm) or "openvino" in fm:
        p = YOLO(str(pt)).export(format="onnx", dynamic=True, imgsz=imgsz, batch=5, simplify=True, **kw)
        shutil.move(p, onnx_p)
        print("onnx", onnx_p, onnx_p.stat().st_size)
    if "onnx_fp16" in fm:
        import onnx
        from onnxruntime.transformers.float16 import convert_float_to_float16
        mm = convert_float_to_float16(onnx.load(str(onnx_p)), keep_io_types=True)
        p16 = out / f"model_{tag}_fp16.onnx"
        onnx.save(mm, str(p16)); print("onnx_fp16", p16, p16.stat().st_size)
    if "onnx_int8" in fm:
        from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
        from onnxruntime.quantization.shape_inference import quant_pre_process
        if not a.calib_images:
            raise SystemExit("--calib-images required for INT8")
        pre = out / f"model_{tag}_pre.onnx"
        quant_pre_process(str(onnx_p), str(pre))

        class R(CalibrationDataReader):
            def __init__(self):
                self.it = iter(calib_batches(a.calib_images, imgsz))
            def get_next(self):
                b = next(self.it, None)
                return None if b is None else {"images": b}
        q = out / f"model_{tag}_int8.onnx"
        quantize_static(str(pre), str(q), R(), quant_format=QuantFormat.QDQ, per_channel=True,
                        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
        pre.unlink(missing_ok=True)
        print("onnx_int8", q, q.stat().st_size)
    if "openvino" in fm or "openvino_int8" in fm:
        import openvino as ov
        model = ov.convert_model(str(onnx_p))
        xml = out / f"model_{tag}_ov.xml"
        ov.save_model(model, str(xml), compress_to_fp16=False); print("openvino", xml)
        if "openvino_int8" in fm:
            import nncf
            ds = nncf.Dataset(list(calib_batches(a.calib_images, imgsz)))
            qm = nncf.quantize(model, ds, preset=nncf.QuantizationPreset.MIXED)
            xq = out / f"model_{tag}_ov_int8.xml"
            ov.save_model(qm, str(xq)); print("openvino_int8", xq)
    if "engine" in fm:  # local TensorRT engine via Ultralytics (needs `tensorrt` wheel); profiles batch 1..5
        p = YOLO(str(pt)).export(format="engine", dynamic=True, batch=5, imgsz=imgsz, half=True, **kw)
        print("engine", p)
    for f in sorted(out.iterdir()):
        print(f"{f.name}\t{f.stat().st_size}\t{sha256_file(f)[:16]}")


if __name__ == "__main__":
    main()
