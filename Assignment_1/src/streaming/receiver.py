"""Per-stream frame ingestion (Agent S).

StreamReceiver(threading.Thread): reads a source continuously (avoids stale RTSP buffering),
samples at infer_fps, resizes to resize_width (keeps aspect), wraps into FramePacket and hands it
to sink(packet) -> bool (pipeline owns the bounded queue; False means dropped). Reconnects with
exponential backoff; never raises out of the thread; stop() cancels promptly.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from typing import Callable
from urllib.parse import unquote, urlparse

# Low-latency FFmpeg options for OpenCV; must be set before the first VideoCapture.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS",
                      "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|stimeout;5000000")
import cv2  # noqa: E402

from src.common.frames import FramePacket, iso, utcnow  # noqa: E402

from .config import StreamConfig  # noqa: E402

log = logging.getLogger(__name__)
Sink = Callable[[FramePacket], bool]


def _local_path(url: str) -> str:
    return unquote(urlparse(url).path) if url.startswith("file://") else url


class StreamReceiver(threading.Thread):
    def __init__(self, cfg: StreamConfig, sink: Sink, *, max_backoff: float = 30.0,
                 open_timeout_ms: int = 5000, read_timeout_ms: int = 5000, decode_threads: int = 2):
        super().__init__(name=f"recv-{cfg.stream_id}", daemon=True)
        self.cfg = cfg
        self.sink = sink
        self.max_backoff = max_backoff
        self.open_timeout_ms = open_timeout_ms
        self.read_timeout_ms = read_timeout_ms
        self.decode_threads = decode_threads  # FFmpeg defaults to one per core: 80+ threads for 5 streams
        # optional: called as (stream_id, frame, perf_counter_ts, source_fps, index) for EVERY decoded frame
        self.on_frame: Callable | None = None
        self._stop_evt = threading.Event()
        self._lock = threading.Lock()
        self._frame_id = 0
        self._status = {
            "stream_id": cfg.stream_id, "name": cfg.name, "source_type": cfg.source_type,
            "source_mode": cfg.source_mode, "url_redacted": cfg.url_redacted,
            "status": "offline", "last_capture_at": None, "frames_received": 0,
            "frames_sampled": 0, "frames_dropped": 0, "reconnects": 0, "last_error": None,
            "location": cfg.location,
        }

    # ------------------------------------------------------------------ public
    @property
    def status(self) -> dict:
        with self._lock:
            return dict(self._status)

    def stop(self, timeout: float | None = 5.0) -> None:
        self._stop_evt.set()
        if timeout is not None and self.is_alive() and threading.current_thread() is not self:
            self.join(timeout)

    @property
    def stopped(self) -> bool:
        return self._stop_evt.is_set()

    # ---------------------------------------------------------------- internals
    def _set(self, **kw) -> None:
        with self._lock:
            self._status.update(kw)

    def _inc(self, key: str, n: int = 1) -> None:
        with self._lock:
            self._status[key] += n

    def _open(self) -> cv2.VideoCapture:
        src = _local_path(self.cfg.url) if self.cfg.is_local_file else self.cfg.url
        params = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, self.open_timeout_ms,
                  cv2.CAP_PROP_READ_TIMEOUT_MSEC, self.read_timeout_ms]
        if self.decode_threads:
            params += [cv2.CAP_PROP_N_THREADS, self.decode_threads]
        cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG, params)
        if not cap.isOpened():
            cap.release()
            raise ConnectionError(f"cannot open {self.cfg.url_redacted}")
        return cap

    def _resize(self, frame):
        w = self.cfg.resize_width
        h0, w0 = frame.shape[:2]
        if w and w0 != w:
            h = max(1, round(h0 * w / w0))
            frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA if w < w0 else cv2.INTER_LINEAR)
        return frame

    def run(self) -> None:  # noqa: C901
        backoff = max(0.1, self.cfg.reconnect_seconds)
        first = True
        while not self._stop_evt.is_set():
            cap = None
            try:
                if not first:
                    self._inc("reconnects")
                self._set(status="reconnecting" if not first else "offline")
                first = False
                cap = self._open()
                self._set(status="online", last_error=None)
                backoff = max(0.1, self.cfg.reconnect_seconds)
                self._read_loop(cap)
            except Exception as e:  # never propagate: keep other streams alive
                self._set(last_error=f"{type(e).__name__}: {e}")
                log.warning("[%s] %s", self.cfg.stream_id, e)
            finally:
                if cap is not None:
                    cap.release()
            if self._stop_evt.is_set():
                break
            self._set(status="reconnecting")
            self._stop_evt.wait(backoff)
            backoff = min(self.max_backoff, backoff * 2)
        self._set(status="stopped")

    def _read_loop(self, cap: cv2.VideoCapture) -> None:
        local = self.cfg.is_local_file
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        if not (1.0 <= src_fps <= 240.0):
            src_fps = 25.0
        frame_period = 1.0 / src_fps
        interval = 1.0 / self.cfg.infer_fps if self.cfg.infer_fps > 0 else 0.0
        next_sample = time.perf_counter()
        t_start = time.perf_counter()
        n_local = n_frames = 0
        while not self._stop_evt.is_set():
            ok, frame = cap.read()
            if not ok or frame is None:
                if local and self.cfg.loop_local_file:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = cap.read()
                if not ok or frame is None:
                    raise ConnectionError("read failed / end of stream")
            now = time.perf_counter()
            captured_at = utcnow()
            self._inc("frames_received")
            if local:  # emulate real-time pacing for files (RTSP is paced by the server)
                n_local += 1
                delay = t_start + n_local * frame_period - now
                if delay > 0:
                    self._stop_evt.wait(delay)
                now = time.perf_counter()
            if self.on_frame is not None:
                try:
                    self.on_frame(self.cfg.stream_id, frame, now, src_fps, n_frames)
                except Exception as e:  # the live view must never break ingestion
                    log.warning("[%s] display sink: %s", self.cfg.stream_id, e)
            n_frames += 1
            if interval and now < next_sample:
                continue
            next_sample = max(next_sample + interval, now) if interval else now
            h0, w0 = frame.shape[:2]
            img = self._resize(frame)
            self._frame_id += 1
            pkt = FramePacket(stream_id=self.cfg.stream_id, frame_id=self._frame_id,
                              captured_at=captured_at, image=img, original_width=w0,
                              original_height=h0, source_mode=self.cfg.source_mode,
                              monotonic_ts=now)
            self._inc("frames_sampled")
            self._set(last_capture_at=iso(captured_at))
            try:
                accepted = self.sink(pkt)
            except Exception as e:
                accepted = False
                self._set(last_error=f"sink error: {type(e).__name__}: {e}")
            if accepted is False:
                self._inc("frames_dropped")


def start_receivers(cfgs, sink: Sink) -> list[StreamReceiver]:
    rs = [StreamReceiver(c, sink) for c in cfgs]
    for r in rs:
        r.start()
    return rs


def stop_receivers(rs: list[StreamReceiver], timeout: float = 5.0) -> None:
    for r in rs:
        r._stop_evt.set()
    deadline = time.monotonic() + timeout
    for r in rs:
        r.join(max(0.0, deadline - time.monotonic()))
