"""Fast pipeline tests (no network/GPU): Queue 1 limits, fairness, micro-batching, association, shutdown."""
import threading
import time

import numpy as np
import pytest

from src.common.events import event_from_predicted, validate_event_dict
from src.common.frames import Detection, FramePacket, PredictedFrame, utcnow
from src.common.settings import Settings
from src.pipeline.app import PipelineApp
from src.pipeline.metrics import PipelineMetrics
from src.pipeline.queues import DropOldestQueue, StreamBuffers
from src.pipeline.worker import PredictionWorker, associate

IMG = np.zeros((36, 64, 3), np.uint8)


def pkt(sid, fid, mode="simulated"):
    return FramePacket(sid, fid, utcnow(), IMG, 1280, 720, mode, time.perf_counter())


class FakeClient:
    """Test double for Agent M's InferenceClient: one call per batch, records sizes."""

    def __init__(self, is_mock=True, delay=0.0, shuffle=False):
        self.calls, self.is_mock, self.delay, self.shuffle = [], is_mock, delay, shuffle

    def model_info(self):
        return {"model_id": "mock-detector", "model_version": "t", "runtime": "mock", "is_mock": self.is_mock}

    def predict_batch(self, packets):
        self.calls.append([(p.stream_id, p.frame_id) for p in packets])
        time.sleep(self.delay)
        out = [PredictedFrame(p, [Detection(0, "rice_bug", 0.9, (10, 20, 110, 220))], utcnow(), len(packets),
                              1.5, "mock-detector", "t", "mock") for p in packets]
        return (out[::-1] if self.shuffle else out), {}


def test_drop_oldest_per_stream():
    m = PipelineMetrics()
    q = StreamBuffers(per_stream_max=2, max_age_s=10, on_drop=m.on_drop)
    for i in range(5):
        q.put(pkt("CAM01", i))
    assert q.depths() == {"CAM01": 2}
    b = q.get_batch(5, 0.0)
    assert [p.frame_id for p in b] == [3, 4]
    assert m.stream_snapshot("CAM01")["dropped_overflow"] == 3


def test_stale_frames_dropped():
    m = PipelineMetrics()
    q = StreamBuffers(per_stream_max=5, max_age_s=0.05, on_drop=m.on_drop)
    q.put(pkt("CAM01", 0))
    time.sleep(0.08)
    q.put(pkt("CAM02", 0))
    b = q.get_batch(5, 0.0)
    assert [(p.stream_id) for p in b] == ["CAM02"]
    assert m.stream_snapshot("CAM01")["dropped_stale"] == 1


def test_fair_round_robin_with_stalled_stream():
    q = StreamBuffers(per_stream_max=4, max_age_s=10)
    q.put(pkt("CAM05", 0))  # CAM05 then stalls forever
    for i in range(4):
        for s in ("CAM01", "CAM02", "CAM03", "CAM04"):
            q.put(pkt(s, i))
    first = q.get_batch(5, 0.0)
    assert len(first) == 5 and len({p.stream_id for p in first}) == 5  # one from each, none starved
    counts = {}
    while True:
        b = q.get_batch(5, 0.0, idle_wait_s=0.01)
        if not b:
            break
        assert len(b) <= 5
        for p in b:
            counts[p.stream_id] = counts.get(p.stream_id, 0) + 1
    assert counts == {"CAM01": 3, "CAM02": 3, "CAM03": 3, "CAM04": 3}  # stalled CAM05 blocks no one


def test_batch_timeout_returns_partial_batch():
    q = StreamBuffers()
    q.put(pkt("CAM01", 0))
    t = time.perf_counter()
    b = q.get_batch(5, 0.05)
    dt = time.perf_counter() - t
    assert len(b) == 1 and 0.04 <= dt < 0.5


def test_batch_fills_before_timeout():
    q = StreamBuffers()
    for s in range(1, 6):
        q.put(pkt(f"CAM0{s}", 0))
    t = time.perf_counter()
    assert len(q.get_batch(5, 1.0)) == 5
    assert time.perf_counter() - t < 0.1


def test_association_reorders_and_counts_mismatch():
    ps = [pkt("CAM01", 1), pkt("CAM02", 7)]
    res, _ = FakeClient(shuffle=True).predict_batch(ps)
    aligned, bad = associate(ps, res)
    assert [(r.packet.stream_id, r.packet.frame_id) for r in aligned] == [("CAM01", 1), ("CAM02", 7)]
    assert bad == 2


def test_worker_one_rpc_per_batch_max5_and_events_valid():
    q1, q2, m, events = StreamBuffers(4, 10), DropOldestQueue(100), PipelineMetrics(), []
    c = FakeClient()
    w = PredictionWorker(q1, q2, c, m, max_batch=5, batch_timeout_s=0.03, model_is_mock=True, event_sink=events.append)
    for i in range(3):
        for s in range(1, 6):
            q1.put(pkt(f"CAM0{s}", i))
    w.start()
    deadline = time.time() + 3
    while len(events) < 15 and time.time() < deadline:
        time.sleep(0.01)
    q1.close(); w.stop(); w.join(2)
    assert len(events) == 15
    assert all(1 <= len(call) <= 5 for call in c.calls)
    assert sum(len(call) for call in c.calls) == 15
    for e in events:
        validate_event_dict(e)
        assert e["source_mode"] == "mock"  # mock model must label events mock


def test_event_source_mode_and_schema():
    p = pkt("CAM04", 3, mode="real")
    pf = PredictedFrame(p, [Detection(1, "leaf_roller", 0.5, (1, 2, 3, 4))], utcnow(), 2, 3.0, "m", "1", "torch-cuda-fp16")
    ev = event_from_predicted(pf, model_is_mock=False, location={"name": "Field"}).to_json_dict()
    validate_event_dict(ev)
    assert ev["source_mode"] == "real" and ev["image_width"] == 1280
    ev2 = event_from_predicted(pf, model_is_mock=True).to_json_dict()
    validate_event_dict(ev2)
    assert ev2["source_mode"] == "mock" and ev2["location"] is None


def _app(tmp_path, mode, client, streams=None):
    s = Settings.from_env(mode=mode, db_path=tmp_path / "e.db")
    return PipelineApp(s, client=client, streams=streams or [], source_mode="file",
                       receiver_factory=lambda c, sink: FakeReceiver(c, sink))


class FakeReceiver(threading.Thread):
    """Test double for Agent S's StreamReceiver; pushes packets at ~50 fps."""

    def __init__(self, cfg, sink):
        super().__init__(daemon=True)
        self.sid, self.sink, self._ev, self.status = cfg["stream_id"], sink, threading.Event(), "online"

    def run(self):
        i = 0
        while not self._ev.wait(0.02):
            self.sink(pkt(self.sid, i)); i += 1

    def stop(self):
        self._ev.set()


def test_real_mode_refuses_mock_model(tmp_path):
    from src.pipeline.app import StartupError
    with pytest.raises(StartupError, match="is_mock"):
        _app(tmp_path, "simulated", FakeClient(is_mock=True)).start()


def test_unreachable_model_refused(tmp_path):
    from src.pipeline.app import StartupError

    class Down(FakeClient):
        def model_info(self):
            raise ConnectionError("refused")
    with pytest.raises(StartupError, match="unreachable"):
        _app(tmp_path, "real", Down()).start()


def test_end_to_end_and_fast_shutdown(tmp_path):
    streams = [{"stream_id": f"CAM0{i}", "name": f"s{i}"} for i in range(1, 6)]
    app = _app(tmp_path, "mock", FakeClient(delay=0.005), streams)
    app.start()
    time.sleep(0.6)
    snap = app.metrics_snapshot()
    st = app.stream_statuses()
    t = time.perf_counter()
    app.stop(timeout=2.0)
    assert time.perf_counter() - t < 2.5
    assert snap["batches"] > 0 and max(int(k) for k in snap["batch_size_histogram"]) <= 5
    assert all(s["frames_inferred"] > 0 for s in st), st
    assert app.frames.get("CAM01") is not None
    items, _ = app.store.query(limit=1000)
    assert items and all(e["source_mode"] == "mock" for e in items)


def test_load_streams_file_mode_uses_s_local_files():
    from src.common.settings import REPO_ROOT
    from src.pipeline.app import _cget, load_streams
    cfgs = load_streams(REPO_ROOT / "config" / "streams.yaml", source_mode="file", synthetic=True)
    assert len(cfgs) == 5
    for c in cfgs:
        assert _cget(c, "url").startswith("file://") and _cget(c, "source_mode") == "simulated"
    rt = load_streams(REPO_ROOT / "config" / "streams.yaml", source_mode="rtsp")
    assert all(_cget(c, "url").startswith("rtsp://") for c in rt)


def test_reconnect_replaces_receiver(tmp_path):
    app = _app(tmp_path, "mock", FakeClient(), [{"stream_id": "CAM01", "name": "s1"}])
    app.start()
    old = app.receivers["CAM01"]
    assert app.reconnect("CAM01") and app.receivers["CAM01"] is not old
    assert not app.reconnect("CAM09")
    assert app.reconnect("CAM01")
    st = app.stream_statuses()[0]
    assert st["reconnects"] == 2 and st["manual_reconnects"] == 2 and st["last_reconnect_at"].endswith("Z")
    time.sleep(0.1)
    app.stop(1.0)
    assert not old.is_alive()
