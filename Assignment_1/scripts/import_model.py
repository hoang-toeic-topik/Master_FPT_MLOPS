#!/usr/bin/env python
"""Import a Colab model bundle: validate, verify SHA256, check classes, smoke-predict, copy, re-point models/current.

uv run python scripts/import_model.py --model-dir /abs/path/to/bundle [--models-root models] [--skip-smoke]
Bundle: best.pt, last.pt (opt), best.onnx (opt), manifest.json, data.yaml (opt). Idempotent.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.model_server.manifest import ModelBundleError, load_manifest, resolve_file, verify_sha  # noqa: E402


def validate_bundle(src: Path, check_weights: bool = True) -> dict:
    m = load_manifest(src)
    resolve_file(src, m, "best_pt")
    verified = verify_sha(src, m)
    if "best_pt" not in verified:
        raise ModelBundleError("manifest.files.best_pt.sha256 is required")
    if check_weights:
        from ultralytics import YOLO
        y = YOLO(str(resolve_file(src, m, "best_pt")))
        names = [y.names[i] for i in sorted(y.names)]
        if names != m["class_names"]:
            raise ModelBundleError(f"best.pt class names {names} != manifest {m['class_names']}")
    return m


def smoke(src: Path, m: dict):
    import cv2
    import numpy as np
    from ultralytics import YOLO
    import ultralytics
    img_path = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"
    img = cv2.imread(str(img_path)) if img_path.exists() else np.full((480, 640, 3), 114, np.uint8)
    r = YOLO(str(resolve_file(src, m, "best_pt"))).predict(img, imgsz=m["input_size"], device="cpu", verbose=False)[0]
    print(f"smoke predict OK: {len(r.boxes)} boxes (CPU, sample image {img_path.name})")


def install(src: Path, m: dict, root: Path) -> Path:
    name = f"{m['model_id']}-{m['model_version']}"
    dst = root / name
    if dst.resolve() != src.resolve():
        tmp = root / f".{name}.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(src, tmp, symlinks=False, ignore=shutil.ignore_patterns("trt_cache"))
        verify_sha(tmp, m)
        if dst.exists():
            shutil.rmtree(dst)
        tmp.rename(dst)
    link_tmp = root / ".current.tmp"
    if link_tmp.is_symlink() or link_tmp.exists():
        link_tmp.unlink()
    link_tmp.symlink_to(name)
    os.replace(link_tmp, root / "current")  # atomic re-point
    return dst


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--models-root", default=str(Path(__file__).resolve().parents[1] / "models"))
    ap.add_argument("--skip-smoke", action="store_true")
    ap.add_argument("--no-load", action="store_true", help="skip Ultralytics load (validation only, tests)")
    a = ap.parse_args(argv)
    src = Path(a.model_dir).resolve()
    try:
        m = validate_bundle(src, check_weights=not a.no_load)
        if not a.skip_smoke and not a.no_load:
            smoke(src, m)
        root = Path(a.models_root)
        root.mkdir(parents=True, exist_ok=True)
        dst = install(src, m, root)
    except ModelBundleError as e:
        print(f"IMPORT FAILED: {e}", file=sys.stderr)
        return 2
    print(f"imported {m['model_id']} {m['model_version']} -> {dst}; models/current -> {dst.name}")
    print(f"classes ({len(m['class_names'])}): {m['class_names']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
