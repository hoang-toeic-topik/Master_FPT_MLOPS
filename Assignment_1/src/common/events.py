"""DetectionEvent (contracts/detection_event.schema.json v1.0.0) as a pydantic model.

One event per inferred frame. `source_mode` must reflect reality:
  mock      -> deterministic fake model (regardless of the source)
  simulated -> looped media file + real model
  real      -> physical/phone camera + real model
  replay    -> recorded/synthetic fixture
"""
from __future__ import annotations

import json
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from src.common.frames import PredictedFrame, iso

SCHEMA_VERSION = "1.0.0"
SCHEMA_PATH = Path(__file__).resolve().parents[2] / "contracts" / "detection_event.schema.json"

SourceMode = Literal["real", "simulated", "mock", "replay"]


class Location(BaseModel):
    model_config = ConfigDict(extra="allow")
    name: Optional[str] = None
    lat: Optional[float] = None
    lon: Optional[float] = None


class DetectionModel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    class_id: int = Field(ge=0)
    class_name: str
    confidence: float = Field(ge=0, le=1)
    bbox_xyxy: list[float] = Field(min_length=4, max_length=4)
    track_id: Optional[int] = None


class DetectionEvent(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    event_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    stream_id: str = Field(pattern=r"^CAM0[1-9]$|^CAM[1-9][0-9]$")
    frame_id: int = Field(ge=0)
    captured_at: str
    inferred_at: str
    model_latency_ms: Optional[float] = Field(default=None, ge=0)
    e2e_latency_ms: Optional[float] = Field(default=None, ge=0)
    batch_size: Optional[int] = Field(default=None, ge=1)
    model_id: str
    model_version: str
    runtime: Optional[str] = None
    image_width: int = Field(ge=1)
    image_height: int = Field(ge=1)
    location: Optional[Location] = None
    source_mode: SourceMode
    detections: list[DetectionModel]

    def to_json_dict(self) -> dict:
        """Contract-shaped dict: optional keys that are None are omitted (except location)."""
        d = self.model_dump(mode="json", exclude_none=True)
        d["location"] = self.location.model_dump(exclude_none=True) if self.location else None
        for det in d["detections"]:
            det.setdefault("track_id", None)
        return d


def resolve_source_mode(model_is_mock: bool, packet_source_mode: str) -> str:
    """mock model always wins; otherwise trust the ingestion-provided mode."""
    if model_is_mock:
        return "mock"
    if packet_source_mode not in ("real", "simulated", "replay"):
        # A real model must never emit "mock"; unknown ingestion modes are treated as simulated.
        return "simulated"
    return packet_source_mode


def event_from_predicted(pf: PredictedFrame, *, model_is_mock: bool,
                         location: dict | None = None,
                         e2e_latency_ms: float | None = None) -> DetectionEvent:
    p = pf.packet
    if e2e_latency_ms is None:
        e2e_latency_ms = max(0.0, (pf.inferred_at - p.captured_at).total_seconds() * 1000.0)
    dets = []
    for d in pf.detections:
        x1, y1, x2, y2 = (float(v) for v in d.bbox_xyxy)
        dets.append(DetectionModel(
            class_id=int(d.class_id), class_name=str(d.class_name),
            confidence=min(1.0, max(0.0, float(d.confidence))),
            bbox_xyxy=[x1, y1, x2, y2], track_id=d.track_id))
    return DetectionEvent(
        stream_id=p.stream_id,
        frame_id=int(p.frame_id),
        captured_at=iso(p.captured_at),
        inferred_at=iso(pf.inferred_at),
        model_latency_ms=max(0.0, float(pf.model_latency_ms)),
        e2e_latency_ms=max(0.0, float(e2e_latency_ms)),
        batch_size=max(1, int(pf.batch_size)),
        model_id=pf.model_id,
        model_version=pf.model_version,
        runtime=pf.runtime or None,
        image_width=int(p.original_width),
        image_height=int(p.original_height),
        location=Location(**location) if location else None,
        source_mode=resolve_source_mode(model_is_mock, p.source_mode),
        detections=dets,
    )


@lru_cache(maxsize=1)
def _validator():
    import jsonschema
    schema = json.loads(SCHEMA_PATH.read_text())
    cls = jsonschema.validators.validator_for(schema)
    return cls(schema, format_checker=cls.FORMAT_CHECKER)


def validate_event_dict(d: dict) -> None:
    """Raise jsonschema.ValidationError if `d` does not satisfy the contract schema."""
    _validator().validate(d)
