"""Pipeline metrics: per-stream counters, FPS, latency percentiles, batch histogram, system."""
from __future__ import annotations

import threading
import time
from collections import Counter, defaultdict, deque


def pct(values, q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    k = min(len(s) - 1, max(0, int(round(q / 100.0 * (len(s) - 1)))))
    return round(s[k], 2)


class _Stream:
    def __init__(self):
        self.received = 0      # packets delivered to pipeline sink (already sampled by ingestion)
        self.inferred = 0
        self.dropped_overflow = 0
        self.dropped_stale = 0
        self.errors = 0
        self.with_detections = 0
        self.infer_times: deque[float] = deque(maxlen=200)
        self.model_ms: deque[float] = deque(maxlen=300)
        self.e2e_ms: deque[float] = deque(maxlen=300)
        self.last_capture_at: str | None = None
        self.last_inference_at: str | None = None


class PipelineMetrics:
    FPS_WINDOW_S = 10.0

    def __init__(self):
        self._lock = threading.Lock()
        self._s: dict[str, _Stream] = defaultdict(_Stream)
        self.batch_hist: Counter = Counter()
        self.last_batch_size = 0
        self.batches = 0
        self.batch_errors = 0
        self.assoc_errors = 0
        self.model_ms: deque[float] = deque(maxlen=1000)
        self.e2e_ms: deque[float] = deque(maxlen=1000)
        self.render_ms: deque[float] = deque(maxlen=1000)
        self.started = time.time()
        self._sys_cache: tuple[float, dict] = (0.0, {})
        self._nvml = None

    def on_received(self, sid: str, captured_iso: str | None = None):
        with self._lock:
            st = self._s[sid]
            st.received += 1
            if captured_iso:
                st.last_capture_at = captured_iso

    def on_drop(self, sid: str, reason: str):
        with self._lock:
            st = self._s[sid]
            if reason == "stale":
                st.dropped_stale += 1
            else:
                st.dropped_overflow += 1

    def on_batch(self, size: int):
        with self._lock:
            self.batch_hist[size] += 1
            self.last_batch_size = size
            self.batches += 1

    def on_batch_error(self, sids):
        with self._lock:
            self.batch_errors += 1
            for s in sids:
                self._s[s].errors += 1

    def on_inferred(self, sid: str, model_ms: float, e2e_ms: float, inferred_iso: str, n_det: int):
        now = time.perf_counter()
        with self._lock:
            st = self._s[sid]
            st.inferred += 1
            st.with_detections += 1 if n_det else 0
            st.infer_times.append(now)
            st.model_ms.append(model_ms)
            st.e2e_ms.append(e2e_ms)
            st.last_inference_at = inferred_iso
            self.model_ms.append(model_ms)
            self.e2e_ms.append(e2e_ms)

    def on_render(self, ms: float):
        with self._lock:
            self.render_ms.append(ms)

    def _fps(self, st: _Stream, now: float) -> float:
        ts = [t for t in st.infer_times if now - t <= self.FPS_WINDOW_S]
        if len(ts) < 2:
            return 0.0
        span = max(now - ts[0], 1e-6)
        return round(len(ts) / max(span, 1.0) if span < self.FPS_WINDOW_S else len(ts) / self.FPS_WINDOW_S, 2)

    def stream_snapshot(self, sid: str) -> dict:
        now = time.perf_counter()
        with self._lock:
            st = self._s[sid]
            return {
                "frames_received": st.received, "frames_inferred": st.inferred,
                "frames_dropped": st.dropped_overflow + st.dropped_stale + st.errors,
                "dropped_overflow": st.dropped_overflow, "dropped_stale": st.dropped_stale,
                "inference_errors": st.errors, "frames_with_detections": st.with_detections,
                "inferred_fps": self._fps(st, now),
                "model_latency_ms_p50": pct(st.model_ms, 50), "model_latency_ms_p95": pct(st.model_ms, 95),
                "e2e_latency_ms_p50": pct(st.e2e_ms, 50), "e2e_latency_ms_p95": pct(st.e2e_ms, 95),
                "last_capture_at": st.last_capture_at, "last_inference_at": st.last_inference_at,
            }

    def stream_ids(self) -> list[str]:
        with self._lock:
            return sorted(self._s)

    def system(self) -> dict:
        now = time.time()
        if now - self._sys_cache[0] < 1.0:
            return self._sys_cache[1]
        out: dict = {}
        try:
            import psutil
            vm = psutil.virtual_memory()
            out.update(cpu_percent=psutil.cpu_percent(interval=None), ram_used_mb=round(vm.used / 2**20),
                       ram_total_mb=round(vm.total / 2**20), ram_percent=vm.percent,
                       process_rss_mb=round(psutil.Process().memory_info().rss / 2**20, 1))
        except Exception as e:  # pragma: no cover
            out["psutil_error"] = str(e)
        try:
            import pynvml
            if self._nvml is None:
                pynvml.nvmlInit()
                self._nvml = pynvml.nvmlDeviceGetHandleByIndex(0)
            u = pynvml.nvmlDeviceGetUtilizationRates(self._nvml)
            m = pynvml.nvmlDeviceGetMemoryInfo(self._nvml)
            out.update(gpu_util_percent=u.gpu, vram_used_mb=round(m.used / 2**20), vram_total_mb=round(m.total / 2**20))
        except Exception as e:
            out["gpu"] = f"unavailable: {type(e).__name__}"
        self._sys_cache = (now, out)
        return out

    def snapshot(self) -> dict:
        sids = self.stream_ids()
        per = {s: self.stream_snapshot(s) for s in sids}
        with self._lock:
            hist = {str(k): v for k, v in sorted(self.batch_hist.items())}
            total_b = sum(self.batch_hist.values())
            mean_b = round(sum(k * v for k, v in self.batch_hist.items()) / total_b, 3) if total_b else None
            g = {
                "uptime_s": round(time.time() - self.started, 1),
                "batches": self.batches, "batch_errors": self.batch_errors,
                "association_errors": self.assoc_errors,
                "current_batch_size": self.last_batch_size, "mean_batch_size": mean_b,
                "batch_size_histogram": hist,
                "model_latency_ms_p50": pct(self.model_ms, 50), "model_latency_ms_p95": pct(self.model_ms, 95),
                "e2e_latency_ms_p50": pct(self.e2e_ms, 50), "e2e_latency_ms_p95": pct(self.e2e_ms, 95),
                "render_ms_p50": pct(self.render_ms, 50), "render_ms_p95": pct(self.render_ms, 95),
            }
        g["inferred_fps_total"] = round(sum(p["inferred_fps"] for p in per.values()), 2)
        g["streams"] = per
        g["system"] = self.system()
        return g
