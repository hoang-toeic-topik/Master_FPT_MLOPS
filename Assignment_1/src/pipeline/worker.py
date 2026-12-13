"""Prediction worker (micro-batching, one PredictBatch RPC per batch) and renderer worker."""
from __future__ import annotations

import logging
import threading
import time
from collections import deque
from contextlib import contextmanager
from typing import Callable, Protocol

import cv2
import numpy as np

from src.common.events import event_from_predicted, resolve_source_mode
from src.common.frames import FramePacket, PredictedFrame, iso
from src.pipeline.metrics import PipelineMetrics
from src.pipeline.queues import DropOldestQueue, StreamBuffers

log = logging.getLogger("a1.pipeline")


class InferenceClientLike(Protocol):
    def predict_batch(self, packets: list[FramePacket]) -> tuple[list[PredictedFrame], dict]: ...


def associate(packets: list[FramePacket], results: list[PredictedFrame]) -> tuple[list[PredictedFrame], int]:
    """Return results aligned to packets (by stream_id/frame_id); count mismatches (dropped)."""
    by_key = {(r.packet.stream_id, int(r.packet.frame_id)): r for r in results}
    out, bad = [], 0
    for i, p in enumerate(packets):
        r = results[i] if i < len(results) else None
        if r is None or r.packet.stream_id != p.stream_id or int(r.packet.frame_id) != int(p.frame_id):
            bad += 1
            r = by_key.get((p.stream_id, int(p.frame_id)))
            if r is None:
                continue
        out.append(r)
    return out, bad


class PredictionWorker(threading.Thread):
    def __init__(self, q1: StreamBuffers, q2: DropOldestQueue, client: InferenceClientLike,
                 metrics: PipelineMetrics, *, max_batch=5, batch_timeout_s=0.04, model_is_mock=True,
                 event_sink: Callable[[dict], object] | None = None, locations: dict | None = None):
        super().__init__(name="prediction-worker", daemon=True)
        self.q1, self.q2, self.client, self.metrics = q1, q2, client, metrics
        self.max_batch, self.batch_timeout_s = max_batch, batch_timeout_s
        self.model_is_mock = model_is_mock
        self.event_sink = event_sink
        self.locations = locations or {}
        self._stop_ev = threading.Event()

    def stop(self):
        self._stop_ev.set()

    def run(self):
        while not self._stop_ev.is_set() and not self.q1.closed:
            batch = self.q1.get_batch(self.max_batch, self.batch_timeout_s)
            if not batch:
                continue
            self.metrics.on_batch(len(batch))
            try:
                results, _meta = self.client.predict_batch(batch)
            except Exception as e:  # model server down / timeout: drop batch, keep going
                log.warning("PredictBatch failed (%s): %s", type(e).__name__, e)
                self.metrics.on_batch_error([p.stream_id for p in batch])
                self._stop_ev.wait(0.2)
                continue
            t_done = time.perf_counter()
            aligned, bad = associate(batch, results)
            if bad:
                self.metrics.assoc_errors += bad
            for pf in aligned:
                p = pf.packet
                p.source_mode = resolve_source_mode(self.model_is_mock, p.source_mode)
                e2e = (t_done - p.monotonic_ts) * 1000.0 if p.monotonic_ts else None
                ev = event_from_predicted(pf, model_is_mock=self.model_is_mock,
                                          location=self.locations.get(p.stream_id), e2e_latency_ms=e2e)
                pf.extra["event"] = ev
                self.metrics.on_inferred(p.stream_id, float(pf.model_latency_ms), ev.e2e_latency_ms or 0.0,
                                         ev.inferred_at, len(pf.detections))
                if self.event_sink:
                    self.event_sink(ev.to_json_dict())
                self.q2.put(pf)


_COLORS = [(0, 200, 255), (60, 220, 60), (255, 120, 0), (200, 60, 255), (0, 80, 255), (255, 255, 0)]
_MODE_COLORS = {"mock": (0, 140, 255), "simulated": (255, 160, 0), "real": (0, 200, 0), "replay": (160, 160, 160)}


def draw_overlay(img: np.ndarray, pf: PredictedFrame | None, orig_w: int, orig_h: int, sid: str) -> None:
    """Draw boxes + mode banner in place. pf=None: no prediction close enough to this frame."""
    if pf is None:
        cv2.rectangle(img, (0, 0), (img.shape[1], 24), (128, 128, 128), -1)
        cv2.putText(img, f"{sid} | waiting for model result", (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1,
                    cv2.LINE_AA)
        return
    p = pf.packet
    # boxes are in ORIGINAL pixels -> scale to the displayed image
    fx, fy = img.shape[1] / orig_w, img.shape[0] / orig_h
    for d in pf.detections:
        x1, y1, x2, y2 = d.bbox_xyxy
        c = _COLORS[d.class_id % len(_COLORS)]
        a, b = (int(x1 * fx), int(y1 * fy)), (int(x2 * fx), int(y2 * fy))
        cv2.rectangle(img, a, b, c, 2)
        label = f"{d.class_name} {d.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (a[0], max(0, a[1] - th - 6)), (a[0] + tw + 4, a[1]), c, -1)
        cv2.putText(img, label, (a[0] + 2, a[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    banner = f"{p.source_mode.upper()} | {p.stream_id} #{p.frame_id} | {len(pf.detections)} boxes | {pf.model_id}"
    cv2.rectangle(img, (0, 0), (img.shape[1], 24), _MODE_COLORS.get(p.source_mode, (128, 128, 128)), -1)
    cv2.putText(img, banner, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    if not pf.detections:
        cv2.putText(img, "no detections (NOT proof of healthy plants)", (6, img.shape[0] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)


def render(pf: PredictedFrame, max_width: int = 960) -> np.ndarray:
    """Render one inferred frame (used when the smooth display path is disabled)."""
    p = pf.packet
    h, w = p.image.shape[:2]
    s = min(1.0, max_width / w)
    img = cv2.resize(p.image, (int(w * s), int(h * s))) if s < 1.0 else p.image.copy()
    draw_overlay(img, pf, p.original_width, p.original_height, p.stream_id)
    return img


class FrameStore:
    """Latest rendered JPEG per stream (+ version counter), viewer count and change notifications."""

    FPS_WINDOW_S = 5.0

    def __init__(self):
        self._lock = threading.Lock()
        self._frames: dict[str, tuple[int, bytes, float]] = {}
        self._times: dict[str, deque[float]] = {}
        self._viewers = 0
        self._subs: list[Callable[[str], None]] = []

    def set(self, sid: str, jpeg: bytes):
        with self._lock:
            v = self._frames.get(sid, (0, b"", 0.0))[0] + 1
            self._frames[sid] = (v, jpeg, time.time())
            self._times.setdefault(sid, deque(maxlen=300)).append(time.perf_counter())
            subs = list(self._subs)
        for cb in subs:
            cb(sid)

    def get(self, sid: str) -> tuple[int, bytes, float] | None:
        with self._lock:
            return self._frames.get(sid)

    def fps(self, sid: str) -> float:
        now = time.perf_counter()
        with self._lock:
            n = sum(1 for t in self._times.get(sid, ()) if now - t <= self.FPS_WINDOW_S)
        return round(n / self.FPS_WINDOW_S, 1)

    def watched(self) -> bool:
        return self._viewers > 0

    @contextmanager
    def viewer(self, on_change: Callable[[str], None] | None = None):
        """Register a live viewer; on_change(stream_id) is called from the display threads."""
        with self._lock:
            self._viewers += 1
            if on_change:
                self._subs.append(on_change)
        try:
            yield self
        finally:
            with self._lock:
                self._viewers -= 1
                if on_change:
                    self._subs.remove(on_change)


class RendererWorker(threading.Thread):
    def __init__(self, q2: DropOldestQueue, store: FrameStore, metrics: PipelineMetrics,
                 jpeg_quality=75, max_width=960, display=None):
        super().__init__(name="renderer", daemon=True)
        self.display = display  # DisplayHub: draws predictions on the full-rate video instead
        self.q2, self.store, self.metrics = q2, store, metrics
        self.q, self.max_width = jpeg_quality, max_width
        self._stop_ev = threading.Event()

    def stop(self):
        self._stop_ev.set()

    def run(self):
        while not self._stop_ev.is_set():
            pf = self.q2.get(timeout=0.2)
            if pf is None:
                continue
            if self.display is not None:
                self.display.on_result(pf)
                continue
            t = time.perf_counter()
            try:
                img = render(pf, self.max_width)
                ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.q])
                if ok:
                    self.store.set(pf.packet.stream_id, buf.tobytes())
            except Exception as e:  # pragma: no cover
                log.warning("render failed: %s", e)
            self.metrics.on_render((time.perf_counter() - t) * 1000)
