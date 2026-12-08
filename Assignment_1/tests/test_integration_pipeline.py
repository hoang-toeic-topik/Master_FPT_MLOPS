"""Integration: separate MOCK gRPC model server + pipeline/API with 5 SYNTHETIC local file sources.

Verifies: 5 streams active and inferring, events validate against contracts/detection_event.schema.json,
per-stream association (stream_id/frame_id/image size consistent per stream), metrics endpoint shape,
batching actually occurs, and the processes stop cleanly. MOCK results only - not model quality evidence.
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import pytest

from conftest import STREAM_IDS, _stop, http_json

pytestmark = pytest.mark.integration
SCHEMA = json.loads((Path(__file__).resolve().parents[1] / "contracts" / "detection_event.schema.json").read_text())


def _wait_streams(base: str, timeout: float = 45.0) -> list[dict]:
    t0, items = time.time(), []
    while time.time() - t0 < timeout:
        items = http_json(f"{base}/api/v1/streams")["items"]
        if len(items) == 5 and all(s["status"] == "online" and s["frames_inferred"] >= 5 for s in items):
            return items
        time.sleep(0.5)
    pytest.fail(f"streams not all online/inferring after {timeout}s: "
                f"{[(s['stream_id'], s['status'], s['frames_inferred']) for s in items]}")


def test_health_reports_mock(mock_a1_stack):
    h = http_json(f"{mock_a1_stack['base_url']}/health")
    assert h["status"] == "ok"
    assert h["mode"] == "mock"
    assert h.get("model_loaded") is True


def test_five_streams_active_and_events_valid(mock_a1_stack):
    import jsonschema

    base = mock_a1_stack["base_url"]
    items = _wait_streams(base)
    assert sorted(s["stream_id"] for s in items) == STREAM_IDS
    assert all(s["source_mode"] == "mock" for s in items), "mock model must be labelled mock"

    # the event writer is asynchronous: wait until the store has caught up (>= 5 events per stream)
    t0 = time.time()
    while True:
        events = http_json(f"{base}/api/v1/detections?limit=1000")["items"]
        per = defaultdict(int)
        for ev in events:
            per[ev["stream_id"]] += 1
        if all(per[s] >= 5 for s in STREAM_IDS) or time.time() - t0 > 20:
            break
        time.sleep(0.5)
    assert all(per[s] >= 5 for s in STREAM_IDS), dict(per)
    validator = jsonschema.Draft202012Validator(SCHEMA)
    for ev in events:
        errs = list(validator.iter_errors(ev))
        assert not errs, f"schema errors for {ev.get('event_id')}: {[e.message for e in errs[:3]]}"
        assert ev["source_mode"] == "mock"

    by_stream = defaultdict(list)
    for ev in events:
        by_stream[ev["stream_id"]].append(ev)
    assert set(by_stream) == set(STREAM_IDS), "every stream must produce its own events"
    for sid, evs in by_stream.items():
        fids = [e["frame_id"] for e in evs]
        assert len(fids) == len(set(fids)), f"{sid}: duplicate frame_id -> association error"
        assert len({(e["image_width"], e["image_height"]) for e in evs}) == 1
        for e in evs:
            for d in e["detections"]:
                x1, y1, x2, y2 = d["bbox_xyxy"]
                assert 0 <= x1 <= x2 <= e["image_width"] and 0 <= y1 <= y2 <= e["image_height"]

    # stream filter returns only that stream
    only = http_json(f"{base}/api/v1/detections?stream_id=CAM03&limit=50")["items"]
    assert only and all(e["stream_id"] == "CAM03" for e in only)


def test_metrics_and_batching(mock_a1_stack):
    base = mock_a1_stack["base_url"]
    _wait_streams(base)
    m = http_json(f"{base}/api/v1/metrics")
    for k in ("batch_size_histogram", "inferred_fps_total", "e2e_latency_ms_p95", "queues", "streams"):
        assert k in m, k
    hist = {int(k): v for k, v in m["batch_size_histogram"].items()}
    assert sum(hist.values()) > 0
    assert max(hist) <= 5
    assert m.get("association_errors", 0) == 0
    agg = http_json(f"{base}/api/v1/detections/aggregate?since=-10m")
    assert set(agg["by_stream"]) <= set(STREAM_IDS)


def test_clean_shutdown(mock_a1_stack):
    """Runs last in this module (file order): SIGINT the pipeline, SIGTERM the model server."""
    api, ms = mock_a1_stack["api_proc"], mock_a1_stack["ms_proc"]
    rc_api = _stop(api, timeout=15)
    rc_ms = _stop(ms, __import__("signal").SIGTERM, timeout=10)
    assert rc_api is not None, "run_a1 did not exit within 15 s after SIGINT (had to be killed)"
    assert rc_ms is not None, "model server did not exit within 10 s after SIGTERM"
