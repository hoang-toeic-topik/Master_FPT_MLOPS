"""Tests for scripts/coco_to_yolo.py (A1.3 data preparation). Synthetic fixtures only."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

PIL = pytest.importorskip("PIL.Image")

_SPEC = importlib.util.spec_from_file_location(
    "coco_to_yolo", Path(__file__).resolve().parents[1] / "scripts" / "coco_to_yolo.py")
c2y = importlib.util.module_from_spec(_SPEC)
sys.modules["coco_to_yolo"] = c2y
_SPEC.loader.exec_module(c2y)

CATS = [
    {"id": 0, "name": "rice-pests", "supercategory": "none"},  # Roboflow unused parent
    {"id": 1, "name": "blight", "supercategory": "rice-pests"},
    {"id": 2, "name": "rice blast", "supercategory": "rice-pests"},
]


def _img(path: Path, w=100, h=80, color=(10, 20, 30)):
    PIL.new("RGB", (w, h), color).save(path)


def _make_split(root: Path, name: str, images: list[dict], anns: list[dict]):
    d = root / name
    d.mkdir(parents=True)
    for im in images:
        if im.pop("_create", True):
            _img(d / im["file_name"], im.pop("_w", im["width"]), im.pop("_h", im["height"]),
                 im.pop("_color", (10, 20, 30)))
        for k in ("_color", "_w", "_h"):
            im.pop(k, None)
    (d / "_annotations.coco.json").write_text(json.dumps({"images": images, "annotations": anns, "categories": CATS}))
    return d


def test_bbox_conversion_and_clipping():
    box, st = c2y.coco_bbox_to_yolo([10, 20, 30, 40], 100, 80)
    assert st is None
    assert box == pytest.approx((0.25, 0.5, 0.3, 0.5))
    box, st = c2y.coco_bbox_to_yolo([-10, 70, 30, 20], 100, 80)
    assert st == "clipped"
    assert box == pytest.approx((0.1, 75 / 80, 0.2, 10 / 80))
    assert c2y.coco_bbox_to_yolo([0, 0, 0, 5], 100, 80) == (None, "invalid")
    assert c2y.coco_bbox_to_yolo([0, 0, float("nan"), 5], 100, 80) == (None, "invalid")
    assert c2y.coco_bbox_to_yolo([99.5, 0, 10, 5], 100, 80, min_box_px=1) == (None, "too_small")


def test_class_mapping_drops_unused_parent():
    mapping, names, dropped = c2y.build_class_mapping(CATS, used_category_ids={1, 2})
    assert names == ["blight", "rice blast"]
    assert mapping == {1: 0, 2: 1}
    assert [c["id"] for c in dropped] == [0]
    mapping, names, _ = c2y.build_class_mapping(CATS, used_category_ids={1, 2}, drop_unused_parent=False)
    assert names[0] == "rice-pests"


def test_roboflow_stem():
    assert c2y.roboflow_source_stem("IMG_12_jpg.rf.abc123def.jpg") == "IMG_12"
    assert c2y.roboflow_source_stem("plain.jpg") == "plain"


def test_end_to_end_with_integrity_findings(tmp_path):
    src = tmp_path / "export"
    _make_split(src, "train", [
        {"id": 1, "file_name": "a_jpg.rf.111.jpg", "width": 100, "height": 80},
        {"id": 2, "file_name": "b_jpg.rf.222.jpg", "width": 100, "height": 80, "_color": (200, 0, 0)},
        {"id": 3, "file_name": "missing.jpg", "width": 100, "height": 80, "_create": False},
        {"id": 4, "file_name": "neg.jpg", "width": 100, "height": 80, "_color": (0, 0, 200)},
        {"id": 5, "file_name": "wrongsize.jpg", "width": 50, "height": 50, "_w": 100, "_h": 80, "_color": (5, 5, 5)},
    ], [
        {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 20, 30, 40]},
        {"id": 2, "image_id": 1, "category_id": 2, "bbox": [90, 70, 20, 20]},   # clipped
        {"id": 3, "image_id": 2, "category_id": 2, "bbox": [0, 0, -1, 5]},     # invalid
        {"id": 4, "image_id": 2, "category_id": 1, "bbox": [0, 0, 10, 10]},
        {"id": 5, "image_id": 3, "category_id": 1, "bbox": [0, 0, 10, 10]},    # image missing
        {"id": 6, "image_id": 99, "category_id": 1, "bbox": [0, 0, 10, 10]},   # unknown image
        {"id": 7, "image_id": 1, "category_id": 7, "bbox": [0, 0, 10, 10]},    # unknown category
        {"id": 8, "image_id": 5, "category_id": 1, "bbox": [0, 0, 10, 10]},
    ])
    valid = _make_split(src, "valid", [
        {"id": 1, "file_name": "a_jpg.rf.999.jpg", "width": 100, "height": 80},  # same pixels+stem as train/a
        {"id": 2, "file_name": "bad.jpg", "width": 100, "height": 80, "_create": False},
    ], [
        {"id": 1, "image_id": 1, "category_id": 2, "bbox": [0, 0, 50, 50]},
        {"id": 2, "image_id": 2, "category_id": 2, "bbox": [0, 0, 50, 50]},
    ])
    (valid / "bad.jpg").write_bytes(b"not a jpeg at all")

    out = tmp_path / "yolo"
    rc = c2y.main(["--src", str(src), "--out", str(out)])
    assert rc == 0
    rep = json.loads((out / "conversion_report.json").read_text())
    assert rep["names"] == ["blight", "rice blast"]
    tr, va = rep["splits"]["train"], rep["splits"]["val"]
    assert tr["images_missing"] == ["missing.jpg"]
    assert tr["boxes_clipped"] == 1 and tr["boxes_invalid"] == 1
    assert tr["unknown_image_refs"] == 1 and tr["unknown_category_refs"] == 1
    assert tr["images_unannotated"] == ["neg.jpg"]
    assert tr["size_mismatch"][0]["file_name"] == "wrongsize.jpg"
    assert tr["images_written"] == 3
    assert tr["boxes_per_class"] == {"blight": 3, "rice blast": 1}
    assert len(va["images_corrupt"]) == 1
    cs = rep["cross_split"]
    assert cs["leakage_risk"] is True
    assert "a" in cs["roboflow_source_stems_across_splits"]
    assert len(cs["exact_duplicates_across_splits"]) == 1

    lab = (out / "labels" / "train" / "a_jpg.rf.111.txt").read_text().split("\n")
    assert lab[0] == "0 0.250000 0.500000 0.300000 0.500000"
    assert lab[1].startswith("1 ")
    # wrong JSON size -> decoded size (100x80) used for normalisation
    assert (out / "labels" / "train" / "wrongsize.txt").read_text().strip() == "0 0.050000 0.062500 0.100000 0.125000"
    assert not (out / "images" / "train" / "neg.jpg").exists()
    y = (out / "data.yaml").read_text()
    assert "train: images/train" in y and "val: images/val" in y and "nc: 2" in y and '1: "rice blast"' in y

    assert c2y.main(["--src", str(src), "--check-only", "--strict"]) == 2


def test_category_mismatch_between_splits(tmp_path):
    src = tmp_path / "e"
    _make_split(src, "train", [{"id": 1, "file_name": "x.jpg", "width": 10, "height": 10}], [])
    d = _make_split(src, "test", [{"id": 1, "file_name": "y.jpg", "width": 10, "height": 10}], [])
    j = json.loads((d / "_annotations.coco.json").read_text())
    j["categories"] = CATS[:2]
    (d / "_annotations.coco.json").write_text(json.dumps(j))
    assert c2y.main(["--src", str(src), "--check-only"]) == 1


def test_keep_unannotated_writes_empty_label(tmp_path):
    src = tmp_path / "e"
    _make_split(src, "train", [{"id": 1, "file_name": "n.jpg", "width": 10, "height": 10}], [])
    out = tmp_path / "o"
    assert c2y.main(["--src", str(src), "--out", str(out), "--keep-unannotated"]) == 0
    assert (out / "labels" / "train" / "n.txt").read_text() == ""
