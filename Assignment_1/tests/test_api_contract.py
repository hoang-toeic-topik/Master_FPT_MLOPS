"""API tests against a seeded SQLite DB (no pipeline, no network)."""
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.common.events import validate_event_dict
from src.common.settings import Settings
from src.pipeline.store import EventStore

T0 = datetime(2026, 1, 7, 10, 0, 0, tzinfo=timezone.utc)


def ev(sid, fid, sec, dets):
    t = (T0 + timedelta(seconds=sec)).isoformat().replace("+00:00", "Z")
    return {"schema_version": "1.0.0", "event_id": str(uuid.uuid4()), "stream_id": sid, "frame_id": fid,
            "captured_at": t, "inferred_at": t, "model_id": "mock-detector", "model_version": "t",
            "image_width": 1280, "image_height": 720, "location": None, "source_mode": "mock",
            "detections": [{"class_id": c, "class_name": n, "confidence": cf, "bbox_xyxy": [1, 2, 3, 4], "track_id": None}
                           for c, n, cf in dets]}


@pytest.fixture
def client(tmp_path):
    st = EventStore(tmp_path / "t.db")
    evs = []
    # CAM01: rice_bug at t=0..4 (incident 1), t=30,31 (incident 2); empty frames at 5..9
    for i, s in enumerate([0, 1, 2, 3, 4, 30, 31]):
        evs.append(ev("CAM01", i, s, [(0, "rice_bug", 0.8)]))
    for i in range(5, 10):
        evs.append(ev("CAM01", 100 + i, i, []))
    # CAM02: leaf_roller low + high conf
    evs.append(ev("CAM02", 0, 2, [(1, "leaf_roller", 0.3), (0, "rice_bug", 0.95)]))
    st.insert_many(evs)
    app = create_app(st, None, Settings.from_env(db_path=tmp_path / "t.db"))
    return TestClient(app)


def test_health_and_streams(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and "mode" in h
    assert [s["stream_id"] for s in client.get("/api/v1/streams").json()["items"]] == ["CAM01", "CAM02"]


def test_detections_order_filters_and_schema(client):
    r = client.get("/api/v1/detections", params={"limit": 1000}).json()
    assert r["count"] == 13
    ts = [e["captured_at"] for e in r["items"]]
    assert ts == sorted(ts, reverse=True)
    for e in r["items"]:
        validate_event_dict(e)
    assert client.get("/api/v1/detections", params={"stream_id": "CAM02"}).json()["count"] == 1
    assert client.get("/api/v1/detections", params={"only_with_detections": True, "stream_id": "CAM01"}).json()["count"] == 7
    r = client.get("/api/v1/detections", params={"class_name": "leaf_roller"}).json()
    assert r["count"] == 1 and [d["class_name"] for d in r["items"][0]["detections"]] == ["leaf_roller"]
    assert client.get("/api/v1/detections", params={"min_confidence": 0.9}).json()["count"] == 1
    r = client.get("/api/v1/detections", params={"since": "2026-01-07T10:00:30Z"}).json()
    assert r["count"] == 2
    r = client.get("/api/v1/detections", params={"until": "2026-01-07T10:00:01Z"}).json()
    assert r["count"] == 2


def test_relative_time(client):
    assert client.get("/api/v1/detections", params={"since": "-30m"}).json()["count"] == 0  # seeded data is old
    assert client.get("/api/v1/detections", params={"since": "-3650d"}).json()["count"] == 13


def test_pagination_cursor(client):
    seen, cur = [], None
    while True:
        p = {"limit": 5}
        if cur:
            p["cursor"] = cur
        r = client.get("/api/v1/detections", params=p).json()
        seen += [e["event_id"] for e in r["items"]]
        cur = r["next_cursor"]
        if not cur:
            break
    assert len(seen) == 13 == len(set(seen))


def test_errors(client):
    for params in ({"since": "yesterday"}, {"limit": 5000}, {"cursor": "!!bad"},
                   {"since": "2026-01-08T00:00:00Z", "until": "2026-01-07T00:00:00Z"}):
        r = client.get("/api/v1/detections", params=params)
        assert r.status_code == 400 and r.json()["error"]["code"] == "INVALID_ARGUMENT", params
    r = client.get("/api/v1/metrics")
    assert r.status_code == 503 and r.json()["error"]["code"] == "UNAVAILABLE"
    r = client.post("/api/v1/streams/CAM01/reconnect")  # TestClient host is not localhost
    assert r.status_code == 403


def test_aggregate_incidents(client):
    r = client.get("/api/v1/detections/aggregate", params={
        "since": "2026-01-07T09:00:00Z", "until": "2026-01-07T11:00:00Z", "incident_gap_seconds": 10}).json()
    c1 = r["by_stream"]["CAM01"]
    assert c1["frames_inferred"] == 12 and c1["frames_with_detections"] == 7 and c1["boxes_total"] == 7
    assert c1["by_class"]["rice_bug"]["incidents"] == 2 and c1["by_class"]["rice_bug"]["boxes"] == 7
    c2 = r["by_stream"]["CAM02"]["by_class"]
    assert c2["leaf_roller"]["max_conf"] == 0.3 and c2["rice_bug"]["incidents"] == 1
    assert sum(b["boxes"] for b in r["buckets"]) == 9
    assert "incidents" in r["definitions"]
    r = client.get("/api/v1/detections/aggregate", params={
        "since": "2026-01-07T09:00:00Z", "until": "2026-01-07T11:00:00Z", "incident_gap_seconds": 60}).json()
    assert r["by_stream"]["CAM01"]["by_class"]["rice_bug"]["incidents"] == 1
