"""Model bundle manifest loading/validation (schema: contracts/model_manifest.schema.json)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

REQUIRED = ["model_id", "model_version", "architecture", "class_names", "input_size", "files"]


class ModelBundleError(RuntimeError):
    """Raised when a model bundle is missing, incomplete or inconsistent. Never fall back to mock."""


def sha256_file(p: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def load_manifest(model_dir: str | Path) -> dict:
    d = Path(model_dir)
    mp = d / "manifest.json"
    if not d.exists():
        raise ModelBundleError(f"model dir not found: {d} (run scripts/import_model.py or use --backend mock)")
    if not mp.is_file():
        raise ModelBundleError(f"manifest.json missing in {d}")
    try:
        m = json.loads(mp.read_text())
    except json.JSONDecodeError as e:
        raise ModelBundleError(f"invalid manifest JSON {mp}: {e}") from e
    missing = [k for k in REQUIRED if k not in m]
    if missing:
        raise ModelBundleError(f"manifest {mp} missing required keys: {missing}")
    if not isinstance(m["class_names"], list) or not m["class_names"] or not all(isinstance(c, str) for c in m["class_names"]):
        raise ModelBundleError("manifest class_names must be a non-empty list of strings")
    return m


def resolve_file(model_dir: str | Path, manifest: dict, key: str, required: bool = True) -> Path | None:
    entry = (manifest.get("files") or {}).get(key)
    if not entry or "path" not in entry:
        if required:
            raise ModelBundleError(f"manifest.files.{key}.path missing")
        return None
    p = Path(model_dir) / entry["path"]
    if not p.is_file():
        if required:
            raise ModelBundleError(f"weights file not found: {p}")
        return None
    return p


def verify_sha(model_dir: str | Path, manifest: dict) -> list[str]:
    """Verify sha256 of every file entry that declares one. Returns list of verified keys."""
    ok = []
    for key, entry in (manifest.get("files") or {}).items():
        if not isinstance(entry, dict) or "path" not in entry:
            continue
        p = Path(model_dir) / entry["path"]
        if not p.is_file():
            continue
        if entry.get("sha256"):
            actual = sha256_file(p)
            if actual != entry["sha256"]:
                raise ModelBundleError(f"sha256 mismatch for {p}: manifest {entry['sha256']} actual {actual}")
            ok.append(key)
    return ok
