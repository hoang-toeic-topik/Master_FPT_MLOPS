#!/usr/bin/env python3
"""COCO-JSON -> YOLO converter and dataset integrity checker (AgriVision AI, A1.3).

Self-contained on purpose: no repository imports, so the same file can be pasted
into the Colab training notebook. Only the standard library is required; Pillow
(or OpenCV) is used, when available, to decode images and detect corruption.

Supported input layouts
-----------------------
1. Roboflow "COCO JSON" export::

       SRC/train/_annotations.coco.json   (+ images in SRC/train/)
       SRC/valid/_annotations.coco.json
       SRC/test/_annotations.coco.json

2. A single COCO file: ``--coco-json FILE --images-dir DIR [--split-name train]``.

Output (Ultralytics layout)::

       OUT/images/{train,val,test}/*.jpg
       OUT/labels/{train,val,test}/*.txt   (class cx cy w h, normalised 0..1)
       OUT/data.yaml
       OUT/conversion_report.json          (all integrity findings)

Checks performed
----------------
* class mapping: COCO category ids -> contiguous YOLO ids (sorted by category id);
  an unused Roboflow "parent" category (name used as another category's
  supercategory and owning no annotations) is dropped; category sets must agree
  across splits.
* bbox validity: non-finite / non-positive width or height -> dropped;
  boxes extending outside the image -> clipped (and counted); boxes smaller than
  ``--min-box-px`` after clipping -> dropped.
* annotation references: unknown image_id / category_id -> dropped and counted.
* images: missing files, undecodable/corrupt files, size mismatch between JSON
  and decoded image (decoded size wins; counted).
* duplicates: exact duplicates by SHA-256 of file bytes (within and across
  splits) and Roboflow variant ancestry (``<stem>_jpg.rf.<hash>.jpg``) shared
  across splits -> reported as leakage risk (not silently removed).
* class distribution: boxes and images per class, per split.
* unannotated images: skipped unless ``--keep-unannotated`` (only use for
  verified negatives).

Usage::

    python scripts/coco_to_yolo.py --src /path/to/roboflow_export --out data/yolo
    python scripts/coco_to_yolo.py --src /path/to/roboflow_export --check-only
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

__version__ = "1.0.0"

SPLIT_ALIASES = {"train": "train", "valid": "val", "val": "val", "validation": "val", "test": "test"}
COCO_FILENAMES = ("_annotations.coco.json", "annotations.json", "instances.json")
_RF_STEM_RE = re.compile(r"^(?P<stem>.+?)_(?:jpg|jpeg|png|bmp|webp)\.rf\.[0-9a-fA-F]+$", re.IGNORECASE)


# --------------------------------------------------------------------------- helpers
def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def roboflow_source_stem(file_name: str) -> str:
    """Return the original (pre-augmentation) stem of a Roboflow export file name.

    ``IMG_12_jpg.rf.abc123.jpg`` -> ``IMG_12``; names without the pattern return
    their stem unchanged.
    """
    stem = Path(file_name).stem
    m = _RF_STEM_RE.match(stem)
    return m.group("stem") if m else stem


def check_image(path: Path) -> tuple[bool, int | None, int | None, str | None]:
    """Decode an image fully. Returns (ok, width, height, error)."""
    if not path.is_file():
        return False, None, None, "missing"
    if path.stat().st_size == 0:
        return False, None, None, "empty file"
    try:
        from PIL import Image  # type: ignore

        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:  # verify() invalidates the handle
            im.load()
            w, h = im.size
        return True, int(w), int(h), None
    except ImportError:
        pass
    except Exception as exc:  # corrupt / truncated / not an image
        return False, None, None, f"corrupt: {type(exc).__name__}: {exc}"
    try:
        import cv2  # type: ignore

        img = cv2.imread(str(path))
        if img is None:
            return False, None, None, "corrupt: cv2.imread returned None"
        h, w = img.shape[:2]
        return True, int(w), int(h), None
    except ImportError:
        return True, None, None, None  # cannot decode: trust JSON sizes


def build_class_mapping(categories: list[dict], used_category_ids: Iterable[int] | None = None,
                        drop_unused_parent: bool = True) -> tuple[dict[int, int], list[str], list[dict]]:
    """Map COCO category ids to contiguous YOLO ids.

    Returns (cat_id -> yolo_id, names indexed by yolo_id, dropped categories).
    """
    used = set(used_category_ids) if used_category_ids is not None else None
    supercats = {c.get("supercategory") for c in categories}
    names_seen: dict[str, int] = {}
    kept, dropped = [], []
    for c in sorted(categories, key=lambda c: int(c["id"])):
        is_parent = c["name"] in supercats and c.get("supercategory") in (None, "", "none", c["name"])
        if drop_unused_parent and is_parent and used is not None and int(c["id"]) not in used:
            dropped.append(c)
            continue
        if c["name"] in names_seen:
            raise ValueError(f"duplicate category name {c['name']!r} (ids {names_seen[c['name']]} and {c['id']})")
        names_seen[c["name"]] = int(c["id"])
        kept.append(c)
    mapping = {int(c["id"]): i for i, c in enumerate(kept)}
    return mapping, [c["name"] for c in kept], dropped


def coco_bbox_to_yolo(bbox: list[float], img_w: int, img_h: int,
                      min_box_px: float = 1.0) -> tuple[tuple[float, float, float, float] | None, str | None]:
    """Convert COCO ``[x, y, w, h]`` (pixels) to YOLO ``(cx, cy, w, h)`` normalised.

    Returns (yolo_box | None, status) with status in {None, "clipped", "invalid", "too_small"}.
    """
    if bbox is None or len(bbox) != 4:
        return None, "invalid"
    try:
        x, y, w, h = (float(v) for v in bbox)
    except (TypeError, ValueError):
        return None, "invalid"
    if not all(math.isfinite(v) for v in (x, y, w, h)) or w <= 0 or h <= 0 or img_w <= 0 or img_h <= 0:
        return None, "invalid"
    x1, y1, x2, y2 = x, y, x + w, y + h
    cx1, cy1 = min(max(x1, 0.0), img_w), min(max(y1, 0.0), img_h)
    cx2, cy2 = min(max(x2, 0.0), img_w), min(max(y2, 0.0), img_h)
    status = "clipped" if (cx1, cy1, cx2, cy2) != (x1, y1, x2, y2) else None
    bw, bh = cx2 - cx1, cy2 - cy1
    if bw < min_box_px or bh < min_box_px:
        return None, "too_small"
    return ((cx1 + bw / 2) / img_w, (cy1 + bh / 2) / img_h, bw / img_w, bh / img_h), status


# --------------------------------------------------------------------------- data classes
@dataclass
class SplitInput:
    name: str          # normalised: train | val | test
    coco_json: Path
    images_dir: Path


@dataclass
class SplitResult:
    name: str
    images_total: int = 0
    images_written: int = 0
    images_missing: list[str] = field(default_factory=list)
    images_corrupt: list[dict] = field(default_factory=list)
    images_unannotated: list[str] = field(default_factory=list)
    size_mismatch: list[dict] = field(default_factory=list)
    annotations_total: int = 0
    boxes_written: int = 0
    boxes_clipped: int = 0
    boxes_invalid: int = 0
    boxes_too_small: int = 0
    boxes_dropped_parent_class: int = 0
    unknown_image_refs: int = 0
    unknown_category_refs: int = 0
    crowd_annotations: int = 0
    boxes_per_class: dict = field(default_factory=dict)
    images_per_class: dict = field(default_factory=dict)
    hashes: dict = field(default_factory=dict)  # sha256 -> [file_name]
    stems: dict = field(default_factory=dict)   # roboflow source stem -> [file_name]


# --------------------------------------------------------------------------- discovery
def discover_splits(src: Path) -> list[SplitInput]:
    found: list[SplitInput] = []
    for child in sorted(p for p in src.iterdir() if p.is_dir()):
        split = SPLIT_ALIASES.get(child.name.lower())
        if not split:
            continue
        for fn in COCO_FILENAMES:
            if (child / fn).is_file():
                found.append(SplitInput(split, child / fn, child))
                break
    if not found:
        for fn in COCO_FILENAMES:
            if (src / fn).is_file():
                found.append(SplitInput("train", src / fn, src))
                break
    names = [s.name for s in found]
    if len(names) != len(set(names)):
        raise ValueError(f"duplicate split names discovered in {src}: {names}")
    return found


def load_coco(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    for key in ("images", "annotations", "categories"):
        if key not in data or not isinstance(data[key], list):
            raise ValueError(f"{path}: missing or invalid COCO key {key!r}")
    return data


# --------------------------------------------------------------------------- conversion
def _safe_target_name(file_name: str) -> str:
    # flatten any sub-directories in COCO file_name to avoid path traversal
    return Path(file_name).name


def convert_split(split: SplitInput, coco: dict, mapping: dict[int, int], names: list[str],
                  dropped_cat_ids: set[int], out: Path | None, min_box_px: float = 1.0,
                  keep_unannotated: bool = False, copy_mode: str = "copy") -> SplitResult:
    res = SplitResult(split.name)
    images = {int(im["id"]): im for im in coco["images"]}
    res.images_total = len(images)
    anns_by_img: dict[int, list[dict]] = defaultdict(list)
    for ann in coco["annotations"]:
        res.annotations_total += 1
        iid, cid = int(ann.get("image_id", -1)), int(ann.get("category_id", -1))
        if iid not in images:
            res.unknown_image_refs += 1
            continue
        if cid in dropped_cat_ids:
            res.boxes_dropped_parent_class += 1
            continue
        if cid not in mapping:
            res.unknown_category_refs += 1
            continue
        if ann.get("iscrowd", 0):
            res.crowd_annotations += 1
        anns_by_img[iid].append(ann)

    boxes_pc: Counter = Counter()
    imgs_pc: Counter = Counter()
    hashes: dict[str, list[str]] = defaultdict(list)
    stems: dict[str, list[str]] = defaultdict(list)

    if out is not None:
        (out / "images" / split.name).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split.name).mkdir(parents=True, exist_ok=True)

    for iid in sorted(images):
        im = images[iid]
        fname = im.get("file_name", "")
        src_path = split.images_dir / fname
        ok, dw, dh, err = check_image(src_path)
        if not ok:
            (res.images_missing if err == "missing" else res.images_corrupt).append(
                fname if err == "missing" else {"file_name": fname, "error": err})
            continue
        jw, jh = int(im.get("width") or 0), int(im.get("height") or 0)
        w, h = (dw, dh) if dw and dh else (jw, jh)
        if dw and dh and (jw, jh) != (dw, dh):
            res.size_mismatch.append({"file_name": fname, "json": [jw, jh], "decoded": [dw, dh]})
        digest = sha256_file(src_path)
        hashes[digest].append(fname)
        stems[roboflow_source_stem(fname)].append(fname)

        lines: list[str] = []
        classes_here: set[str] = set()
        for ann in anns_by_img.get(iid, []):
            box, status = coco_bbox_to_yolo(ann.get("bbox"), w, h, min_box_px)
            if status == "invalid":
                res.boxes_invalid += 1
                continue
            if status == "too_small":
                res.boxes_too_small += 1
                continue
            if status == "clipped":
                res.boxes_clipped += 1
            yid = mapping[int(ann["category_id"])]
            lines.append(f"{yid} {box[0]:.6f} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f}")
            boxes_pc[names[yid]] += 1
            classes_here.add(names[yid])
        if not lines and not keep_unannotated:
            res.images_unannotated.append(fname)
            continue
        if not lines:
            res.images_unannotated.append(fname)
        for c in classes_here:
            imgs_pc[c] += 1
        res.boxes_written += len(lines)
        res.images_written += 1
        if out is not None:
            tgt = _safe_target_name(fname)
            dst_img = out / "images" / split.name / tgt
            if dst_img.exists() or dst_img.is_symlink():
                dst_img.unlink()
            if copy_mode == "symlink":
                os.symlink(src_path.resolve(), dst_img)
            else:
                shutil.copy2(src_path, dst_img)
            (out / "labels" / split.name / (Path(tgt).stem + ".txt")).write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    res.boxes_per_class = {n: boxes_pc.get(n, 0) for n in names}
    res.images_per_class = {n: imgs_pc.get(n, 0) for n in names}
    res.hashes = dict(hashes)
    res.stems = dict(stems)
    return res


def cross_split_findings(results: list[SplitResult]) -> dict[str, Any]:
    dup_within = {r.name: [v for v in r.hashes.values() if len(v) > 1] for r in results}
    by_hash: dict[str, list[tuple[str, str]]] = defaultdict(list)
    by_stem: dict[str, set[str]] = defaultdict(set)
    for r in results:
        for hsh, files in r.hashes.items():
            for f in files:
                by_hash[hsh].append((r.name, f))
        for stem in r.stems:
            by_stem[stem].add(r.name)
    dup_across = [[f"{s}/{f}" for s, f in v] for v in by_hash.values() if len({s for s, _ in v}) > 1]
    stem_across = sorted(k for k, v in by_stem.items() if len(v) > 1)
    return {
        "exact_duplicates_within_split": dup_within,
        "exact_duplicates_across_splits": dup_across,
        "roboflow_source_stems_across_splits": stem_across,
        "leakage_risk": bool(dup_across or stem_across),
    }


def write_data_yaml(out: Path, names: list[str], splits: list[str]) -> Path:
    lines = [f"# generated by coco_to_yolo.py v{__version__}", f"path: {out.resolve()}"]
    for key in ("train", "val", "test"):
        if key in splits:
            lines.append(f"{key}: images/{key}")
    lines.append(f"nc: {len(names)}")
    lines.append("names:")
    lines += [f"  {i}: {json.dumps(n)}" for i, n in enumerate(names)]
    p = out / "data.yaml"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def run(splits: list[SplitInput], out: Path | None, min_box_px: float = 1.0,
        keep_unannotated: bool = False, copy_mode: str = "copy",
        drop_unused_parent: bool = True) -> dict[str, Any]:
    if not splits:
        raise ValueError("no COCO splits found")
    cocos = {s.name: load_coco(s.coco_json) for s in splits}
    # categories must agree across splits (by id and name)
    ref_split = splits[0].name
    ref_cats = sorted((int(c["id"]), c["name"]) for c in cocos[ref_split]["categories"])
    for s in splits[1:]:
        cats = sorted((int(c["id"]), c["name"]) for c in cocos[s.name]["categories"])
        if cats != ref_cats:
            raise ValueError(f"category mismatch between splits {ref_split!r} and {s.name!r}: {ref_cats} vs {cats}")
    used = {int(a["category_id"]) for c in cocos.values() for a in c["annotations"] if "category_id" in a}
    mapping, names, dropped = build_class_mapping(cocos[ref_split]["categories"], used, drop_unused_parent)
    dropped_ids = {int(c["id"]) for c in dropped}
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
    results = [convert_split(s, cocos[s.name], mapping, names, dropped_ids, out, min_box_px,
                             keep_unannotated, copy_mode) for s in splits]
    report: dict[str, Any] = {
        "tool": "coco_to_yolo.py",
        "version": __version__,
        "class_mapping": [{"yolo_id": y, "coco_category_id": c, "name": names[y]} for c, y in sorted(mapping.items(), key=lambda kv: kv[1])],
        "dropped_categories": [{"id": c["id"], "name": c["name"], "reason": "unused parent/supercategory"} for c in dropped],
        "splits": {},
        "totals": {},
        "cross_split": cross_split_findings(results),
        "settings": {"min_box_px": min_box_px, "keep_unannotated": keep_unannotated, "copy_mode": copy_mode},
    }
    tot: Counter = Counter()
    class_tot: Counter = Counter()
    for r in results:
        d = {k: v for k, v in r.__dict__.items() if k not in ("hashes", "stems")}
        d["unique_hashes"] = len(r.hashes)
        report["splits"][r.name] = d
        for k in ("images_total", "images_written", "annotations_total", "boxes_written", "boxes_clipped",
                  "boxes_invalid", "boxes_too_small", "unknown_image_refs", "unknown_category_refs"):
            tot[k] += getattr(r, k)
        tot["images_missing"] += len(r.images_missing)
        tot["images_corrupt"] += len(r.images_corrupt)
        tot["images_unannotated"] += len(r.images_unannotated)
        class_tot.update(r.boxes_per_class)
    report["totals"] = dict(tot)
    report["totals"]["boxes_per_class"] = {n: class_tot.get(n, 0) for n in names}
    report["names"] = names
    if out is not None:
        write_data_yaml(out, names, [r.name for r in results])
        (out / "conversion_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _summary(report: dict) -> str:
    t = report["totals"]
    lines = [f"classes ({len(report['names'])}): {report['names']}"]
    for name, s in report["splits"].items():
        lines.append(f"  {name:5s}: images {s['images_written']}/{s['images_total']} boxes {s['boxes_written']} "
                     f"clipped {s['boxes_clipped']} invalid {s['boxes_invalid']} small {s['boxes_too_small']} "
                     f"missing {len(s['images_missing'])} corrupt {len(s['images_corrupt'])} "
                     f"unannotated {len(s['images_unannotated'])}")
    lines.append(f"  boxes per class: {t['boxes_per_class']}")
    cs = report["cross_split"]
    lines.append(f"  exact duplicates across splits: {len(cs['exact_duplicates_across_splits'])}; "
                 f"shared Roboflow source stems across splits: {len(cs['roboflow_source_stems_across_splits'])}; "
                 f"leakage_risk={cs['leakage_risk']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--src", type=Path, help="Roboflow COCO export root (train/valid/test sub-dirs)")
    g.add_argument("--coco-json", type=Path, help="single COCO annotation file")
    ap.add_argument("--images-dir", type=Path, help="images directory for --coco-json (default: its folder)")
    ap.add_argument("--split-name", default="train", help="split name for --coco-json (train|val|test)")
    ap.add_argument("--out", type=Path, help="output YOLO dataset directory")
    ap.add_argument("--check-only", action="store_true", help="only run integrity checks, write nothing")
    ap.add_argument("--report", type=Path, help="also write the JSON report here")
    ap.add_argument("--min-box-px", type=float, default=1.0)
    ap.add_argument("--keep-unannotated", action="store_true", help="keep images without boxes (verified negatives only)")
    ap.add_argument("--copy-mode", choices=["copy", "symlink"], default="copy")
    ap.add_argument("--keep-parent-category", action="store_true", help="do not drop unused Roboflow parent category")
    ap.add_argument("--strict", action="store_true", help="exit 2 if any missing/corrupt image or invalid box")
    a = ap.parse_args(argv)
    if not a.check_only and a.out is None:
        ap.error("--out is required unless --check-only")
    if a.src:
        splits = discover_splits(a.src)
    else:
        split = SPLIT_ALIASES.get(a.split_name.lower(), a.split_name)
        splits = [SplitInput(split, a.coco_json, a.images_dir or a.coco_json.parent)]
    try:
        report = run(splits, None if a.check_only else a.out, a.min_box_px, a.keep_unannotated,
                     a.copy_mode, not a.keep_parent_category)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if a.report:
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(_summary(report))
    t = report["totals"]
    if a.strict and (t["images_missing"] or t["images_corrupt"] or t["boxes_invalid"]):
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
