"""Environment-driven settings for the A1 pipeline + API (owned by Agent U).

All values can be overridden by environment variables (see `.env.example`).
Nothing here binds to a public interface by default.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

VALID_MODES = ("mock", "simulated", "real")


def _env(name: str, default: str) -> str:
    v = os.environ.get(name)
    return default if v is None or v == "" else v


def _env_int(name: str, default: int) -> int:
    return int(_env(name, str(default)))


def _env_float(name: str, default: float) -> float:
    return float(_env(name, str(default)))


def _env_bool(name: str, default: bool) -> bool:
    return _env(name, "1" if default else "0").strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    mode: str = "mock"                       # A1_MODE: mock | simulated | real
    model_grpc_target: str = "127.0.0.1:50051"
    model_timeout_s: float = 5.0             # per PredictBatch deadline
    api_host: str = "127.0.0.1"
    api_port: int = 8001
    db_path: Path = REPO_ROOT / "data" / "a1_events.db"
    retention_days: float = 7.0
    retention_max_events: int = 2_000_000
    streams_config: Path = REPO_ROOT / "config" / "streams.yaml"
    web_dir: Path = REPO_ROOT / "web"
    # Queue 1 / scheduler
    q1_per_stream_max: int = 2               # per-stream buffer (drop-oldest beyond this)
    q1_max_age_s: float = 1.0                # frames older than this are dropped as stale
    max_batch: int = 5
    batch_timeout_ms: float = 40.0
    # Queue 2
    q2_max: int = 20
    # Renderer
    jpeg_quality: int = 75
    render_max_width: int = 960
    mjpeg_max_fps: float = 25.0
    # Live view (independent of inference rate). display_fps=0 => show only the inferred frames.
    display_fps: float = 25.0
    display_width: int = 640
    display_delay_s: float = 0.45            # playout buffer: smooths jitter and aligns boxes with frames
    conf_threshold: float = 0.0              # 0 => model server default
    reconnect_allowed_hosts: tuple[str, ...] = field(default=("127.0.0.1", "::1", "localhost"))

    @classmethod
    def from_env(cls, **overrides) -> "Settings":
        s = cls(
            mode=_env("A1_MODE", "mock").lower(),
            model_grpc_target=_env("MODEL_GRPC_TARGET",
                                   f"127.0.0.1:{_env('MODEL_GRPC_PORT', '50051')}"),
            model_timeout_s=_env_float("A1_MODEL_TIMEOUT_S", 5.0),
            api_host=_env("A1_API_HOST", "127.0.0.1"),
            api_port=_env_int("A1_API_PORT", 8001),
            db_path=Path(_env("A1_DB_PATH", str(REPO_ROOT / "data" / "a1_events.db"))),
            retention_days=_env_float("A1_RETENTION_DAYS", 7.0),
            retention_max_events=_env_int("A1_RETENTION_MAX_EVENTS", 2_000_000),
            streams_config=Path(_env("A1_STREAMS_CONFIG", str(REPO_ROOT / "config" / "streams.yaml"))),
            web_dir=Path(_env("A1_WEB_DIR", str(REPO_ROOT / "web"))),
            q1_per_stream_max=_env_int("A1_Q1_PER_STREAM", 2),
            q1_max_age_s=_env_float("A1_Q1_MAX_AGE_S", 1.0),
            max_batch=_env_int("A1_MAX_BATCH", 5),
            batch_timeout_ms=_env_float("A1_BATCH_TIMEOUT_MS", 40.0),
            q2_max=_env_int("A1_Q2_MAX", 20),
            jpeg_quality=_env_int("A1_JPEG_QUALITY", 75),
            render_max_width=_env_int("A1_RENDER_MAX_WIDTH", 960),
            mjpeg_max_fps=_env_float("A1_MJPEG_MAX_FPS", 25.0),
            display_fps=_env_float("A1_DISPLAY_FPS", 25.0),
            display_width=_env_int("A1_DISPLAY_WIDTH", 640),
            display_delay_s=_env_float("A1_DISPLAY_DELAY_S", 0.45),
            conf_threshold=_env_float("A1_CONF_THRESHOLD", 0.0),
        )
        if overrides:
            s = replace(s, **overrides)
        s.validate()
        return s

    def validate(self) -> None:
        if self.mode not in VALID_MODES:
            raise ValueError(f"A1_MODE must be one of {VALID_MODES}, got {self.mode!r}")
        if not 1 <= self.max_batch <= 64:
            raise ValueError("max_batch must be in [1, 64]")
        if self.q1_per_stream_max < 1 or self.q2_max < 1:
            raise ValueError("queue sizes must be >= 1")
