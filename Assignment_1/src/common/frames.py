"""Shared in-process data structures (coordinator-owned contract, v1.0.0).

FramePacket flows: receiver (S) -> Queue 1 -> prediction worker (U) -> model client (M).
PredictedFrame flows: prediction worker -> Queue 2 -> renderer / event store (U).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


@dataclass(slots=True)
class FramePacket:
    stream_id: str
    frame_id: int                 # monotonic per stream session
    captured_at: datetime         # UTC, set when frame is read from the source
    image: np.ndarray             # BGR uint8, possibly resized by ingestion
    original_width: int           # source frame size BEFORE ingestion resize
    original_height: int
    source_mode: str = "simulated"  # real | simulated | mock | replay
    monotonic_ts: float = 0.0     # time.perf_counter() at capture, for latency

    @property
    def scale_to_original(self) -> tuple[float, float]:
        h, w = self.image.shape[:2]
        return self.original_width / w, self.original_height / h


@dataclass(slots=True)
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]  # ORIGINAL frame pixels
    track_id: int | None = None


@dataclass(slots=True)
class PredictedFrame:
    packet: FramePacket
    detections: list[Detection]
    inferred_at: datetime
    batch_size: int
    model_latency_ms: float
    model_id: str
    model_version: str
    runtime: str
    extra: dict = field(default_factory=dict)
