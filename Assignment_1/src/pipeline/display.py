"""Smooth live view, decoupled from inference.

The model only sees `infer_fps` frames per stream (5 by default). Showing just those frames looks like a
slideshow, so the receivers also hand every decoded frame to the DisplayHub:

  receiver --(all frames)--> DisplayHub --(~25 fps, paced)--> FrameStore --> WebSocket / MJPEG
  renderer --(predictions)-----^

Each stream has a short playout buffer (`delay_s`). It absorbs network jitter and gives the model time to
answer, so boxes are drawn on (nearly) the frame they were computed from instead of trailing behind.
Frames are only drawn/encoded at full rate while somebody is watching (1 fps otherwise, for snapshots).
"""
from __future__ import annotations

import logging
import threading
import time
from collections import deque

import cv2
import numpy as np

from src.common.frames import PredictedFrame
from src.pipeline.worker import FrameStore, draw_overlay

log = logging.getLogger("a1.display")


class _Playout(threading.Thread):
    def __init__(self, hub: "DisplayHub", sid: str):
        super().__init__(name=f"display-{sid}", daemon=True)
        self.hub, self.sid = hub, sid
        self.buf: deque[tuple[float, float, np.ndarray, int, int]] = deque()  # ts, period, image, orig w, h
        self.results: deque[PredictedFrame] = deque(maxlen=30)
        self.cond = threading.Condition()
        self.last_push = 0.0

    def push(self, ts: float, period: float, img, ow: int, oh: int) -> None:
        with self.cond:
            self.buf.append((ts, period, img, ow, oh))
            while len(self.buf) > 1 and ts - self.buf[0][0] > self.hub.delay_s + 1.0:
                self.buf.popleft()  # renderer stalled: never accumulate delay or memory
            self.cond.notify()

    def nearest(self, ts: float) -> PredictedFrame | None:
        with self.cond:
            if not self.results:
                return None
            pf = min(self.results, key=lambda r: abs(r.packet.monotonic_ts - ts))
        return pf if abs(pf.packet.monotonic_ts - ts) <= self.hub.max_box_age_s else None

    def run(self) -> None:
        play_at = 0.0
        while not self.hub.stopped:
            with self.cond:
                if not self.buf:
                    self.cond.wait(0.2)
                    continue
                ts, period, img, ow, oh = self.buf.popleft()
            # Paced clock: advance by the nominal frame period and steer gently towards ts + delay,
            # so arrival jitter is smoothed out. Resync after gaps (reconnect, nobody watching).
            target = ts + self.hub.delay_s
            play_at += period
            err = target - play_at
            play_at = target if abs(err) > 0.5 else play_at + 0.05 * err
            wait = play_at - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            t0 = time.perf_counter()
            try:
                draw_overlay(img, self.nearest(ts), ow, oh, self.sid)
                ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.hub.jpeg_quality])
                if ok:
                    self.hub.store.set(self.sid, jpg.tobytes())
            except Exception as e:  # pragma: no cover
                log.warning("[%s] display failed: %s", self.sid, e)
            if self.hub.on_render:
                self.hub.on_render((time.perf_counter() - t0) * 1000)


class DisplayHub:
    def __init__(self, store: FrameStore, *, fps: float = 25.0, width: int = 640, delay_s: float = 0.45,
                 jpeg_quality: int = 75, max_box_age_s: float = 0.6, on_render=None):
        self.store, self.fps, self.width, self.delay_s = store, fps, width, delay_s
        self.jpeg_quality, self.max_box_age_s, self.on_render = jpeg_quality, max_box_age_s, on_render
        self.stopped = False
        self._lock = threading.Lock()
        self._s: dict[str, _Playout] = {}

    def _stream(self, sid: str) -> _Playout:
        with self._lock:
            p = self._s.get(sid)
            if p is None:
                p = self._s[sid] = _Playout(self, sid)
                p.start()
            return p

    def on_frame(self, sid: str, frame: np.ndarray, ts: float, src_fps: float, index: int) -> None:
        """Called from the receiver thread for every decoded frame; must be cheap and must not keep `frame`."""
        step = max(1, int(src_fps / self.fps + 0.3))  # e.g. 60 fps source -> every 2nd frame
        if index % step:
            return
        p = self._stream(sid)
        if not self.store.watched() and ts - p.last_push < 1.0:
            return
        p.last_push = ts
        h, w = frame.shape[:2]
        s = min(1.0, self.width / w)
        img = cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_LINEAR) if s < 1 else frame.copy()
        p.push(ts, step / src_fps, img, w, h)

    def on_result(self, pf: PredictedFrame) -> None:
        p = self._stream(pf.packet.stream_id)
        with p.cond:
            p.results.append(pf)

    def stop(self, timeout: float = 1.0) -> None:
        self.stopped = True
        for p in list(self._s.values()):
            p.join(timeout)
