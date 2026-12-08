"""Queue 1 (per-stream bounded buffers + fair round-robin micro-batch scheduler) and Queue 2."""
from __future__ import annotations

import threading
import time
from collections import deque
from typing import Callable

from src.common.frames import FramePacket


class StreamBuffers:
    """Queue 1. One bounded deque per stream; put() never blocks (drop-oldest).

    get_batch() waits for the first frame, then up to `timeout_s` more for the batch to fill,
    and picks frames round-robin (one per stream per round, rotating start) so a busy stream
    cannot starve others and a stalled stream (empty buffer) never blocks anyone.
    Frames older than `max_age_s` are dropped as stale when dequeued.
    """

    def __init__(self, per_stream_max: int = 2, max_age_s: float = 1.0,
                 on_drop: Callable[[str, str], None] | None = None):
        self.per_stream_max = per_stream_max
        self.max_age_s = max_age_s
        self._bufs: dict[str, deque[FramePacket]] = {}
        self._order: list[str] = []
        self._rr = 0
        self._cond = threading.Condition()
        self._closed = False
        self._on_drop = on_drop or (lambda sid, reason: None)

    def put(self, pkt: FramePacket) -> bool:
        with self._cond:
            if self._closed:
                return False
            buf = self._bufs.get(pkt.stream_id)
            if buf is None:
                buf = self._bufs[pkt.stream_id] = deque()
                self._order.append(pkt.stream_id)
            if len(buf) >= self.per_stream_max:
                buf.popleft()
                self._on_drop(pkt.stream_id, "overflow")
            if not pkt.monotonic_ts:
                pkt.monotonic_ts = time.perf_counter()
            buf.append(pkt)
            self._cond.notify()
            return True

    def _total(self) -> int:
        return sum(len(b) for b in self._bufs.values())

    def depths(self) -> dict[str, int]:
        with self._cond:
            return {k: len(v) for k, v in self._bufs.items()}

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    @property
    def closed(self) -> bool:
        return self._closed

    def _drop_stale(self, now: float) -> None:
        for sid, buf in self._bufs.items():
            while buf and now - buf[0].monotonic_ts > self.max_age_s:
                buf.popleft()
                self._on_drop(sid, "stale")

    def get_batch(self, max_n: int, timeout_s: float, idle_wait_s: float = 0.2) -> list[FramePacket]:
        """Return 0..max_n packets. Empty list on idle timeout or close."""
        with self._cond:
            end_idle = time.perf_counter() + idle_wait_s
            while not self._closed:
                self._drop_stale(time.perf_counter())
                if self._total() > 0:
                    break
                rem = end_idle - time.perf_counter()
                if rem <= 0:
                    return []
                self._cond.wait(rem)
            if self._closed:
                return []
            deadline = time.perf_counter() + timeout_s
            while not self._closed and self._total() < max_n:
                rem = deadline - time.perf_counter()
                if rem <= 0:
                    break
                self._cond.wait(rem)
            self._drop_stale(time.perf_counter())
            out: list[FramePacket] = []
            n = len(self._order)
            if n == 0:
                return out
            while len(out) < max_n and self._total() > 0:
                for i in range(n):
                    sid = self._order[(self._rr + i) % n]
                    buf = self._bufs[sid]
                    if buf and len(out) < max_n:
                        out.append(buf.popleft())
            self._rr = (self._rr + 1) % n
            return out


class DropOldestQueue:
    """Queue 2: bounded, put never blocks, oldest item dropped when full."""

    def __init__(self, maxsize: int = 20):
        self.maxsize = maxsize
        self._dq: deque = deque()
        self._cond = threading.Condition()
        self._closed = False
        self.dropped = 0

    def put(self, item) -> bool:
        with self._cond:
            if self._closed:
                return False
            if len(self._dq) >= self.maxsize:
                self._dq.popleft()
                self.dropped += 1
            self._dq.append(item)
            self._cond.notify()
            return True

    def get(self, timeout: float = 0.2):
        with self._cond:
            end = time.perf_counter() + timeout
            while not self._dq and not self._closed:
                rem = end - time.perf_counter()
                if rem <= 0:
                    return None
                self._cond.wait(rem)
            return self._dq.popleft() if self._dq else None

    def qsize(self) -> int:
        return len(self._dq)

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()
