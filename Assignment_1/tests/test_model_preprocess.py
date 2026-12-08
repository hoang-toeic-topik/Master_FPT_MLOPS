import json

import numpy as np
import pytest

from src.model_server.manifest import ModelBundleError, load_manifest, sha256_file, verify_sha
from src.model_server.preprocess import decode_onnx_output, letterbox, reverse_boxes


def test_letterbox_roundtrip_known_box():
    img = np.zeros((360, 1280, 3), np.uint8)  # wide frame -> vertical padding
    lb, r, pad = letterbox(img, 640)
    assert lb.shape == (640, 640, 3) and r == 0.5 and pad == (0, 230)
    box_enc = np.array([[100, 50, 300, 250]], np.float32)  # encoded-image px
    box_lb = box_enc * r + np.array([pad[0], pad[1], pad[0], pad[1]])
    back = reverse_boxes(box_lb, r, pad, 1280, 360, sx=1.5, sy=1.5)  # ingestion downscaled by 1.5
    np.testing.assert_allclose(back[0], [150, 75, 450, 375], atol=1e-3)


def test_reverse_clips_to_image():
    out = reverse_boxes(np.array([[-10, -10, 700, 700]]), 1.0, (0, 0), 640, 480)
    assert out[0].tolist() == [0, 0, 640, 480]


def test_decode_raw_and_e2e_layouts():
    raw = np.zeros((4 + 3, 10), np.float32)  # (4+nc, anchors), two overlapping boxes class 1
    raw[:4, 0] = [100, 100, 50, 50]; raw[5, 0] = 0.9
    raw[:4, 1] = [102, 100, 50, 50]; raw[5, 1] = 0.8
    raw[:4, 2] = [300, 300, 20, 20]; raw[6, 2] = 0.7
    b, s, c = decode_onnx_output(raw, 0.25, 0.5)
    assert len(b) == 2 and set(c.tolist()) == {1, 2}
    np.testing.assert_allclose(b[0], [75, 75, 125, 125])
    e2e = np.zeros((300, 6), np.float32); e2e[0] = [1, 2, 3, 4, 0.9, 2]
    b, s, c = decode_onnx_output(e2e, 0.25, 0.5)
    assert len(b) == 1 and c[0] == 2


def _bundle(tmp_path, sha=None):
    (tmp_path / "best.pt").write_bytes(b"fake")
    m = {"model_id": "x", "model_version": "1", "architecture": "yolo26n", "class_names": ["a", "b"],
         "input_size": 640, "files": {"best_pt": {"path": "best.pt", "sha256": sha or sha256_file(tmp_path / "best.pt")}}}
    (tmp_path / "manifest.json").write_text(json.dumps(m))
    return m


def test_manifest_validation(tmp_path):
    with pytest.raises(ModelBundleError):
        load_manifest(tmp_path / "nope")
    with pytest.raises(ModelBundleError):
        load_manifest(tmp_path)  # no manifest
    m = _bundle(tmp_path)
    assert verify_sha(tmp_path, load_manifest(tmp_path)) == ["best_pt"]
    _bundle(tmp_path, sha="0" * 64)
    with pytest.raises(ModelBundleError, match="sha256 mismatch"):
        verify_sha(tmp_path, load_manifest(tmp_path))
    assert m["class_names"] == ["a", "b"]


def test_missing_weights_fails_no_mock_fallback(tmp_path):
    from src.model_server.backends import build_backend
    with pytest.raises(ModelBundleError):
        build_backend("onnx", str(tmp_path / "missing"), "cpu")
    with pytest.raises(ModelBundleError):
        build_backend("torch", None, "cpu")


def test_import_model_idempotent(tmp_path):
    from scripts.import_model import main
    src = tmp_path / "bundle"; src.mkdir(); _bundle(src)
    root = tmp_path / "models"
    for _ in range(2):
        assert main(["--model-dir", str(src), "--models-root", str(root), "--no-load"]) == 0
    assert (root / "current").is_symlink() and (root / "current" / "best.pt").read_bytes() == b"fake"
    _bundle(src, sha="0" * 64)
    assert main(["--model-dir", str(src), "--models-root", str(root), "--no-load"]) == 2
