"""Live view: full-rate playout, nearest-prediction overlay, frame WebSocket."""
import time
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from src.api.main import create_app
from src.common.frames import FramePacket, PredictedFrame
from src.common.settings import Settings
from src.pipeline.display import DisplayHub
from src.pipeline.store import EventStore
from src.pipeline.worker import FrameStore

IMG = np.zeros((720, 1280, 3), np.uint8)


def _pred(ts, fid=1):
    p = FramePacket("CAM01", fid, datetime.now(timezone.utc), IMG, 1280, 720, "simulated", ts)
    return PredictedFrame(packet=p, detections=[], inferred_at=p.captured_at, batch_size=1, model_latency_ms=1.0,
                          model_id="m", model_version="1", runtime="t", extra={})


def _feed(hub, n, fps=50.0):
    for i in range(n):
        hub.on_frame("CAM01", IMG, time.perf_counter(), fps, i)
        time.sleep(1 / fps)


def test_display_plays_at_target_rate_only_when_watched():
    store = FrameStore()
    hub = DisplayHub(store, fps=25, delay_s=0.05)
    try:
        _feed(hub, 25)
        time.sleep(0.2)
        idle = store.get("CAM01")[0]
        assert idle <= 2  # nobody watching: about 1 fps
        seen = []
        with store.viewer(seen.append):
            _feed(hub, 50)  # 1 s of a 50 fps source -> every 2nd frame
            time.sleep(0.2)
        assert 20 <= len(seen) <= 26
    finally:
        hub.stop()


def test_overlay_uses_nearest_prediction_and_ignores_old_ones():
    hub = DisplayHub(FrameStore(), max_box_age_s=0.6)
    try:
        for ts, fid in ((10.0, 1), (10.2, 2), (10.4, 3)):
            hub.on_result(_pred(ts, fid))
        s = hub._stream("CAM01")
        assert s.nearest(10.22).packet.frame_id == 2
        assert s.nearest(10.39).packet.frame_id == 3
        assert s.nearest(12.0) is None
    finally:
        hub.stop()


@pytest.fixture
def ws_app(tmp_path):
    store = FrameStore()
    db = EventStore(tmp_path / "t.db")
    app = create_app(db, SimpleNamespace(frames=store), Settings.from_env(db_path=tmp_path / "t.db"))
    return TestClient(app), store


def test_ws_frames_message_format(ws_app):
    client, store = ws_app
    with client.websocket_connect("/api/v1/ws/frames") as ws:
        deadline = time.time() + 2
        while not store.watched() and time.time() < deadline:
            time.sleep(0.01)
        store.set("CAM01", b"\xff\xd8jpeg")
        msg = ws.receive_bytes()
    assert msg[0] == 5 and msg[1:6] == b"CAM01" and msg[6:] == b"\xff\xd8jpeg"


def test_ws_frames_refuses_other_origins(ws_app):
    client, _ = ws_app
    with pytest.raises(WebSocketDisconnect) as e:
        with client.websocket_connect("/api/v1/ws/frames", headers={"origin": "http://evil.example"}):
            pass
    assert e.value.code == 1008
