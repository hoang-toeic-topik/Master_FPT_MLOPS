"""Load config/streams.yaml into dataclasses (Agent S).

- `${VAR}` / `${VAR:-default}` in string values are expanded from the environment
  (e.g. MEDIAMTX_HOST, SERVER_HOST) so nothing is hard-coded to one machine.
- simulate_phones=True maps phone streams to their fallback_media_file (published by
  scripts/start_streams.sh --simulate-phones at phone1/phone2) and labels them source_mode="simulated".
- local_files=True replaces every URL with a local media file (file:// mode) so tests and the
  mock demo run without MediaMTX.
"""
from __future__ import annotations

import argparse
import os
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config" / "streams.yaml"
_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def expand_env(value: str) -> str:
    return _ENV_RE.sub(lambda m: os.environ.get(m.group(1), m.group(2) or ""), value)


def _expand(obj: Any) -> Any:
    if isinstance(obj, str):
        return expand_env(obj)
    if isinstance(obj, dict):
        return {k: _expand(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand(v) for v in obj]
    return obj


@dataclass(slots=True)
class StreamConfig:
    stream_id: str
    name: str
    source_type: str              # file_loop | phone | rtsp
    url: str                      # rtsp://..., file:///abs/path.mp4 or a plain local path
    infer_fps: float = 5.0
    resize_width: int = 1280
    reconnect_seconds: float = 3.0
    media_file: str | None = None
    fallback_media_file: str | None = None
    location: dict | None = None
    source_mode: str = "real"     # real | simulated | mock | replay
    loop_local_file: bool = True  # only for local-file URLs

    @property
    def url_redacted(self) -> str:
        return re.sub(r"//[^@/]+@", "//***@", self.url)

    @property
    def is_local_file(self) -> bool:
        return self.url.startswith("file://") or "://" not in self.url


@dataclass(slots=True)
class StreamsConfig:
    streams: list[StreamConfig] = field(default_factory=list)
    defaults: dict = field(default_factory=dict)


def _resolve_media(path: str | None) -> str | None:
    if not path:
        return None
    p = Path(path)
    return str(p if p.is_absolute() else REPO_ROOT / p)


def _source_mode(stream: dict, media: str | None) -> str:
    if stream.get("source_mode"):
        return stream["source_mode"]
    if stream.get("source_type") == "phone":
        return "real"
    # AV1-AV3 replay YouTube-derived footage => simulated feeds; synthetic test media => simulated too
    return "simulated"


def _subject(name: str, path_name: str) -> str:
    """'AV1 rice bug (YouTube-derived, looped)' -> 'rice bug'; phones -> path name (phone1)."""
    base = re.sub(r"\s*\(.*?\)\s*", " ", name)
    base = re.sub(r"^AV\d+\s+", "", base).strip()
    return path_name if "phone" in base.lower() or not base else base


def load_streams(path: str | Path | None = None, *, simulate_phones: bool = False,
                 local_files: bool = False, synthetic: bool = False) -> StreamsConfig:
    """Load streams.

    synthetic=True: streams are labeled "AVn SYNTHETIC test stream (placeholder for ...)" and, with
    local_files, read media/synthetic_avN.mp4 (N = position 1..5). Use it too when publishing with
    start_streams.sh --synthetic. simulate_phones=True: phones renamed "AVn phoneN SIMULATED from file (...)".
    local_files implies simulate_phones (phones read their fallback file, labeled simulated).
    """
    path = Path(path or os.environ.get("A1_STREAMS_CONFIG", DEFAULT_CONFIG))
    raw = _expand(yaml.safe_load(path.read_text()) or {})
    d = raw.get("defaults", {}) or {}
    out: list[StreamConfig] = []
    for i, s in enumerate(raw.get("streams", []) or [], start=1):
        sc = StreamConfig(
            stream_id=s["stream_id"], name=s.get("name", s["stream_id"]),
            source_type=s.get("source_type", "rtsp"), url=s["url"],
            infer_fps=float(s.get("infer_fps", d.get("infer_fps", 5))),
            resize_width=int(s.get("resize_width", d.get("resize_width", 1280))),
            reconnect_seconds=float(s.get("reconnect_seconds", d.get("reconnect_seconds", 3))),
            media_file=_resolve_media(s.get("media_file")),
            fallback_media_file=_resolve_media(s.get("fallback_media_file")),
            location=s.get("location"), source_mode=_source_mode(s, s.get("media_file")),
        )
        path_name = sc.url.rstrip("/").rsplit("/", 1)[-1]
        if synthetic:
            # never show a YouTube-derived or phone name over synthetic footage
            sc = replace(sc, source_mode="simulated",
                         name=f"AV{i} SYNTHETIC test stream (placeholder for {_subject(sc.name, path_name)} feed)")
        elif sc.source_type == "phone" and (simulate_phones or local_files):
            fb = Path(sc.fallback_media_file).name if sc.fallback_media_file else "fallback file"
            sc = replace(sc, source_mode="simulated", name=f"AV{i} {path_name} SIMULATED from file ({fb})")
        if local_files:
            if synthetic:
                f = str(REPO_ROOT / "media" / f"synthetic_av{i}.mp4")
            else:
                f = sc.media_file or sc.fallback_media_file
            if f:
                sc = replace(sc, url=Path(f).as_uri(), source_mode="simulated")
        out.append(sc)
    return StreamsConfig(streams=out, defaults=d)


def add_cli_args(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
    p.add_argument("--streams-config", default=None)
    p.add_argument("--simulate-phones", action="store_true",
                   help="phone streams read fallback media published at phone1/phone2 (labeled simulated)")
    p.add_argument("--local-files", action="store_true", help="read media files directly (no MediaMTX)")
    p.add_argument("--synthetic", action="store_true", help="with --local-files: use media/synthetic_avN.mp4")
    return p


if __name__ == "__main__":
    a = add_cli_args(argparse.ArgumentParser()).parse_args()
    for s in load_streams(a.streams_config, simulate_phones=a.simulate_phones,
                          local_files=a.local_files, synthetic=a.synthetic).streams:
        print(s.stream_id, s.source_type, s.source_mode, s.url_redacted, s.infer_fps, s.resize_width)
