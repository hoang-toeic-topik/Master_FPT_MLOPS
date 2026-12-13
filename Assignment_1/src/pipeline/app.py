"""Pipeline orchestrator: receivers -> Queue 1 -> prediction worker -> Queue 2 -> renderer -> FrameStore,
and prediction worker -> EventStore (SQLite).

Integration points (owned by other agents, imported lazily, never modified here):
  * Agent M: src.model_server.client.InferenceClient(target).predict_batch(packets) -> (list[PredictedFrame], meta)
             and .model_info() / get_model_info() -> object with is_mock, model_id, class_names.
  * Agent S: src.streaming.config.load_streams(path, simulate_phones=, local_files=, synthetic=)
             -> StreamsConfig(streams=[StreamConfig]); src.streaming.receiver.StreamReceiver(cfg, sink)
             (Thread; .status dict; stop(timeout)). --source-mode file => S's local_files mode.
Fallbacks: FallbackGrpcClient (contract stubs) if M's client is absent; FileLoopReceiver only for
plain-dict stream configs (unit tests).
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import yaml

from src.common.frames import Detection, FramePacket, PredictedFrame, iso, utcnow
from src.common.settings import REPO_ROOT, Settings
from src.pipeline.display import DisplayHub
from src.pipeline.metrics import PipelineMetrics
from src.pipeline.queues import DropOldestQueue, StreamBuffers
from src.pipeline.store import EventStore
from src.pipeline.worker import FrameStore, PredictionWorker, RendererWorker

log = logging.getLogger("a1.app")


class StartupError(RuntimeError):
    pass


# ---------------------------------------------------------------- model client
class FallbackGrpcClient:
    """Minimal contract client (used only if src.model_server.client is absent)."""

    def __init__(self, target: str, timeout_s: float = 5.0, conf: float = 0.0):
        import grpc
        from src.common.gen import inference_pb2 as pb, inference_pb2_grpc as pbg
        self.pb, self.timeout, self.conf = pb, timeout_s, conf
        self.channel = grpc.insecure_channel(target, options=[("grpc.max_send_message_length", 64 << 20),
                                                              ("grpc.max_receive_message_length", 64 << 20)])
        self.stub = pbg.InferenceServiceStub(self.channel)

    def model_info(self):
        return self.stub.GetModelInfo(self.pb.ModelInfoRequest(), timeout=self.timeout)

    def predict_batch(self, packets):
        frames = []
        for p in packets:
            ok, buf = cv2.imencode(".jpg", p.image, [cv2.IMWRITE_JPEG_QUALITY, 85])
            h, w = p.image.shape[:2]
            sx, sy = p.scale_to_original
            frames.append(self.pb.FrameInput(stream_id=p.stream_id, frame_id=p.frame_id, image_jpeg=buf.tobytes(),
                                             width=w, height=h, scale_to_original_x=sx, scale_to_original_y=sy,
                                             captured_at=iso(p.captured_at)))
        resp = self.stub.PredictBatch(self.pb.PredictBatchRequest(frames=frames, conf_threshold=self.conf),
                                      timeout=self.timeout)
        now = utcnow()
        by_key = {(p.stream_id, p.frame_id): p for p in packets}
        out = []
        for r in resp.results:
            p = by_key.get((r.stream_id, r.frame_id))
            if p is None:
                continue
            dets = [Detection(d.class_id, d.class_name, d.confidence, (d.x1, d.y1, d.x2, d.y2)) for d in r.detections]
            out.append(PredictedFrame(p, dets, now, resp.batch_size, resp.model_latency_ms,
                                      resp.model_id, resp.model_version, resp.runtime))
        return out, {"batch_size": resp.batch_size, "model_latency_ms": resp.model_latency_ms}

    def close(self):
        self.channel.close()


def make_client(settings: Settings):
    try:
        from src.model_server.client import InferenceClient  # Agent M
        try:
            return InferenceClient(settings.model_grpc_target, timeout_s=settings.model_timeout_s)
        except TypeError:
            return InferenceClient(settings.model_grpc_target)
    except ImportError:
        log.info("src.model_server.client not found; using FallbackGrpcClient")
        return FallbackGrpcClient(settings.model_grpc_target, settings.model_timeout_s, settings.conf_threshold)


def get_model_info(client):
    for name in ("model_info", "get_model_info"):
        fn = getattr(client, name, None)
        if fn:
            return fn()
    raise StartupError("inference client exposes no model_info()")


def check_model(mode: str, client) -> dict:
    """Refuse real/simulated modes on a mock or unreachable model server."""
    try:
        info = get_model_info(client)
    except Exception as e:
        raise StartupError(f"model server unreachable ({type(e).__name__}: {e}). Start it first, e.g. "
                           f"`uv run python -m src.model_server --backend mock` for mock mode.") from e
    g = (lambda k, d=None: info.get(k, d)) if isinstance(info, dict) else (lambda k, d=None: getattr(info, k, d))
    is_mock = bool(g("is_mock", False))
    if mode in ("real", "simulated") and is_mock:
        raise StartupError(f"A1_MODE={mode} refused: model server reports is_mock=true "
                           f"(model_id={g('model_id')}). Load real weights or use --mode mock.")
    if mode == "mock" and not is_mock:
        log.warning("mode=mock but model server is a real model; events will still be labeled by model (real)")
    return {"model_id": g("model_id", ""), "model_version": g("model_version", ""), "runtime": g("runtime", ""),
            "is_mock": is_mock, "class_names": list(g("class_names", []) or []), "max_batch": g("max_batch", 0)}


# ---------------------------------------------------------------- receivers
def _cget(c, key, default=None):
    """Read a field from a stream config that is either S's StreamConfig dataclass or a plain dict."""
    if isinstance(c, dict):
        return c.get(key, default)
    return getattr(c, key, default)


def load_streams(path: Path, source_mode: str = "rtsp", synthetic: bool = False,
                 simulate_phones: bool = False) -> list:
    """Return stream configs. Uses Agent S's loader; source_mode='file' -> S's local_files mode."""
    try:
        from src.streaming.config import load_streams as s_load  # Agent S
    except ImportError:  # fallback for environments without S's module
        raw = yaml.safe_load(Path(path).read_text())
        d = raw.get("defaults", {})
        return [{**d, **s} for s in raw["streams"]]
    cfg = s_load(path, simulate_phones=simulate_phones, local_files=(source_mode == "file"), synthetic=synthetic)
    return list(cfg.streams)


class FileLoopReceiver(threading.Thread):
    """Fallback local file-loop receiver used only for dict configs (tests / no Agent S module).
    Labeled 'simulated'."""

    def __init__(self, cfg: dict, sink, infer_fps: float = 5.0, resize_width: int = 1280):
        super().__init__(name=f"rx-{cfg['stream_id']}", daemon=True)
        self.cfg, self.sink = cfg, sink
        self.sid = cfg["stream_id"]
        f = cfg.get("media_file") or cfg.get("fallback_media_file")
        self.path = str(REPO_ROOT / f) if f and not Path(f).is_absolute() else f
        self.period = 1.0 / max(0.1, float(cfg.get("infer_fps", infer_fps)))
        self.resize_width = int(cfg.get("resize_width", resize_width))
        self._stop_ev = threading.Event()
        self._status = "offline"
        self.frames_read = 0

    @property
    def status(self) -> dict:
        return {"status": self._status, "frames_received": self.frames_read}

    def stop(self, timeout: float | None = None):
        self._stop_ev.set()
        if timeout is not None and self.is_alive() and threading.current_thread() is not self:
            self.join(timeout)

    def run(self):
        fid = 0
        while not self._stop_ev.is_set():
            cap = cv2.VideoCapture(self.path) if self.path else None
            if cap is None or not cap.isOpened():
                self._status = "reconnecting"
                self._stop_ev.wait(3)
                continue
            self._status = "online"
            src_fps = cap.get(cv2.CAP_PROP_FPS) or 25
            step = max(1, int(round(src_fps * self.period)))
            n, nxt = 0, time.perf_counter()
            while not self._stop_ev.is_set():
                if not cap.grab():
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                n += 1
                self.frames_read += 1
                if n % step:
                    continue
                ok, img = cap.retrieve()
                if not ok:
                    continue
                oh, ow = img.shape[:2]
                if self.resize_width and ow > self.resize_width:
                    img = cv2.resize(img, (self.resize_width, int(oh * self.resize_width / ow)))
                self.sink(FramePacket(self.sid, fid, utcnow(), img, ow, oh, "simulated", time.perf_counter()))
                fid += 1
                nxt += self.period
                self._stop_ev.wait(max(0.0, nxt - time.perf_counter()))
            cap.release()
        self._status = "stopped"


def make_receiver(cfg, sink):
    """S's StreamReceiver for StreamConfig objects; FileLoopReceiver only for plain-dict configs."""
    if isinstance(cfg, dict):
        return FileLoopReceiver(cfg, sink)
    from src.streaming.receiver import StreamReceiver  # Agent S
    return StreamReceiver(cfg, sink)


# ---------------------------------------------------------------- orchestrator
@dataclass
class ModelState:
    model_id: str = ""
    model_version: str = ""
    runtime: str = ""
    is_mock: bool = True
    loaded: bool = False


class PipelineApp:
    def __init__(self, settings: Settings, client=None, streams: list | None = None,
                 source_mode: str = "rtsp", receiver_factory=None, synthetic: bool = False,
                 simulate_phones: bool = False):
        self.settings = settings
        self.metrics = PipelineMetrics()
        self.q1 = StreamBuffers(settings.q1_per_stream_max, settings.q1_max_age_s, on_drop=self.metrics.on_drop)
        self.q2 = DropOldestQueue(settings.q2_max)
        self.frames = FrameStore()
        self.store = EventStore(settings.db_path, settings.retention_days, settings.retention_max_events)
        self.client = client
        self.streams_cfg = streams
        self.source_mode = source_mode  # file | rtsp
        self.synthetic, self.simulate_phones = synthetic, simulate_phones
        self.receiver_factory = receiver_factory or make_receiver
        self.receivers: dict[str, object] = {}
        self._rx_lock = threading.Lock()
        self.manual_reconnects: dict[str, int] = {}
        self.last_reconnect_at: dict[str, str] = {}
        self.model = ModelState()
        self.worker = self.renderer = self.display = None
        self.started = False

    def sink(self, pkt: FramePacket) -> bool:
        self.metrics.on_received(pkt.stream_id, iso(pkt.captured_at))
        return self.q1.put(pkt)

    def _cfg(self, sid: str):
        for c in self.streams_cfg or []:
            if _cget(c, "stream_id") == sid:
                return c
        return None

    def start(self) -> None:
        s = self.settings
        if self.client is None:
            self.client = make_client(s)
        info = check_model(s.mode, self.client)
        self.model = ModelState(info["model_id"], info["model_version"], info["runtime"], info["is_mock"], True)
        if self.streams_cfg is None:
            self.streams_cfg = load_streams(s.streams_config, self.source_mode, self.synthetic, self.simulate_phones)
        locations = {_cget(c, "stream_id"): _cget(c, "location") for c in self.streams_cfg}
        self.store.start()
        self.worker = PredictionWorker(self.q1, self.q2, self.client, self.metrics, max_batch=s.max_batch,
                                       batch_timeout_s=s.batch_timeout_ms / 1000, model_is_mock=self.model.is_mock,
                                       event_sink=self.store.submit, locations=locations)
        # Full-rate display needs receivers that expose every decoded frame (S's StreamReceiver does).
        rx = {_cget(c, "stream_id"): self.receiver_factory(c, self.sink) for c in self.streams_cfg}
        if s.display_fps > 0 and rx and all(hasattr(r, "on_frame") for r in rx.values()):
            self.display = DisplayHub(self.frames, fps=s.display_fps, width=s.display_width,
                                      delay_s=s.display_delay_s, jpeg_quality=s.jpeg_quality,
                                      on_render=self.metrics.on_render)
        self.renderer = RendererWorker(self.q2, self.frames, self.metrics, s.jpeg_quality, s.render_max_width,
                                       display=self.display)
        self.worker.start()
        self.renderer.start()
        for sid, r in rx.items():
            self._start_receiver(sid, r)
        self.started = True
        log.info("pipeline started: mode=%s model=%s mock=%s source=%s streams=%s", s.mode, self.model.model_id,
                 self.model.is_mock, self.source_mode, list(self.receivers))

    def _start_receiver(self, sid: str, r) -> None:
        if self.display is not None:
            r.on_frame = self.display.on_frame
        self.receivers[sid] = r
        r.start()

    @staticmethod
    def _signal_stop(r) -> None:
        try:
            r.stop(timeout=None)  # signal only; joined below (S's stop() joins when timeout is given)
        except TypeError:
            r.stop()
        except Exception:
            pass

    def stop(self, timeout: float = 3.0) -> None:
        t0 = time.perf_counter()
        for r in list(self.receivers.values()):
            self._signal_stop(r)
        self.q1.close()
        if self.worker:
            self.worker.stop()
            self.worker.join(timeout)
        self.q2.close()
        if self.renderer:
            self.renderer.stop()
            self.renderer.join(timeout)
        if self.display:
            self.display.stop()
        for r in list(self.receivers.values()):
            j = getattr(r, "join", None)
            if j and getattr(r, "is_alive", lambda: False)():
                j(max(0.1, timeout - (time.perf_counter() - t0)))
        self.store.stop(timeout)
        close = getattr(self.client, "close", None)
        if close:
            close()
        self.started = False

    # ------------------- API runtime protocol -------------------
    def reconnect(self, stream_id: str) -> bool:
        """Safe reconnect: signal the old receiver to stop, start a fresh one with the same config.
        frame_id restarts per (re)connect session, as the contract specifies."""
        c = self._cfg(stream_id)
        if c is None or not self.started:
            return False
        with self._rx_lock:
            self.manual_reconnects[stream_id] = self.manual_reconnects.get(stream_id, 0) + 1
            self.last_reconnect_at[stream_id] = iso(utcnow())
            old = self.receivers.get(stream_id)
            if old is not None:
                fn = getattr(old, "reconnect", None)
                if fn:
                    fn()
                    return True
                self._signal_stop(old)
            self._start_receiver(stream_id, self.receiver_factory(c, self.sink))
        log.info("reconnect requested for %s", stream_id)
        return True

    def stream_statuses(self) -> list[dict]:
        out = []
        depths = self.q1.depths()
        for c in self.streams_cfg or []:
            sid = _cget(c, "stream_id")
            r = self.receivers.get(sid)
            st = getattr(r, "status", None) if r else None
            st = st() if callable(st) else st
            st = st if isinstance(st, dict) else {"status": str(st or "stopped")}
            m = self.metrics.stream_snapshot(sid)
            local = (self.source_mode == "file") or bool(getattr(c, "is_local_file", False))
            src_type = "file_loop" if local else _cget(c, "source_type", "rtsp")
            cfg_mode = st.get("source_mode") or _cget(c, "source_mode") or ("simulated" if local else "real")
            src_mode = "mock" if self.model.is_mock else cfg_mode
            url = st.get("url_redacted") or _cget(c, "url_redacted") or _cget(c, "url") or _cget(c, "media_file") or ""
            out.append({
                "stream_id": sid, "name": _cget(c, "name", sid), "source_type": src_type,
                "source_mode": src_mode, "url_redacted": _redact(str(url)),
                "status": st.get("status", "offline"),
                "last_capture_at": st.get("last_capture_at") or m["last_capture_at"],
                "last_inference_at": m["last_inference_at"],
                "frames_received": st.get("frames_received", m["frames_received"]),
                "frames_inferred": m["frames_inferred"],
                "frames_dropped": m["frames_dropped"] + int(st.get("frames_dropped", 0) or 0),
                "inferred_fps": m["inferred_fps"], "display_fps": self.frames.fps(sid), "location": _cget(c, "location"),
                # extras (not in the minimal contract shape)
                "frames_sampled": st.get("frames_sampled", m["frames_received"]),
                # receiver-internal auto reconnects + manual API reconnects (new receiver resets its own counters)
                "reconnects": int(st.get("reconnects") or 0) + self.manual_reconnects.get(sid, 0),
                "manual_reconnects": self.manual_reconnects.get(sid, 0),
                "last_reconnect_at": self.last_reconnect_at.get(sid),
                "last_error": st.get("last_error"),
                "queue1_depth": depths.get(sid, 0),
            })
        return out

    def metrics_snapshot(self) -> dict:
        m = self.metrics.snapshot()
        d = self.q1.depths()
        m["queues"] = {"queue1_total": sum(d.values()), "queue1_per_stream": d,
                       "queue1_per_stream_max": self.q1.per_stream_max, "queue2": self.q2.qsize(),
                       "queue2_max": self.q2.maxsize, "queue2_dropped": self.q2.dropped,
                       "event_writer": self.store.queue_depth(), "event_write_dropped": self.store.write_dropped}
        m["config"] = {"max_batch": self.settings.max_batch, "batch_timeout_ms": self.settings.batch_timeout_ms,
                       "q1_max_age_s": self.settings.q1_max_age_s, "source_mode": self.source_mode}
        m["mode"] = self.settings.mode
        m["model"] = vars(self.model)
        return m

    def health(self) -> dict:
        return {"mode": self.settings.mode, "model_id": self.model.model_id, "model_loaded": self.model.loaded,
                "model_is_mock": self.model.is_mock}


def _redact(url: str) -> str:
    import re
    return re.sub(r"//[^/@]+@", "//***@", url)
