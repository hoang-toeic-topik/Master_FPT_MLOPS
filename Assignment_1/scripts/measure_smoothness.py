#!/usr/bin/env python
"""Measure what a dashboard viewer actually receives (display FPS, frame gaps) together with CPU/GPU load.

  uv run python scripts/measure_smoothness.py --seconds 20 [--transport ws|mjpeg] [--out reports/...json]

Gap = time between two consecutive frames of one camera as received by a client; a smooth 25 FPS
stream has gaps of ~40 ms, and large p95/max gaps are what is seen as stutter.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import threading
import time
import urllib.request
from collections import defaultdict

import psutil


def pct(v, q):
    s = sorted(v)
    return round(s[min(len(s) - 1, int(q / 100 * (len(s) - 1) + 0.5))], 1) if s else None


def mjpeg(base, sid, t_end, out):
    with urllib.request.urlopen(f"{base}/api/v1/streams/{sid}/mjpeg", timeout=10) as r:
        while time.perf_counter() < t_end:
            n = 0
            while True:
                line = r.readline()
                if not line:
                    return
                if line.lower().startswith(b"content-length"):
                    n = int(line.split(b":")[1])
                if line == b"\r\n" and n:
                    break
            r.read(n)
            out[sid].append((time.perf_counter(), n))


async def ws_client(base, t_end, out):
    import websockets
    async with websockets.connect(base.replace("http", "ws") + "/api/v1/ws/frames", max_size=None,
                                  compression=None) as ws:
        while time.perf_counter() < t_end:
            m = await asyncio.wait_for(ws.recv(), 10)
            k = m[0]
            out[m[1:1 + k].decode()].append((time.perf_counter(), len(m) - 1 - k))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8001")
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--transport", choices=["ws", "mjpeg"], default="ws")
    ap.add_argument("--out")
    a = ap.parse_args()
    get = lambda p: json.load(urllib.request.urlopen(a.base + p, timeout=10))  # noqa: E731
    sids = [s["stream_id"] for s in get("/api/v1/streams")["items"]]
    out, t_end = defaultdict(list), time.perf_counter() + a.seconds
    if a.transport == "mjpeg":
        th = [threading.Thread(target=mjpeg, args=(a.base, s, t_end, out), daemon=True) for s in sids]
    else:
        th = [threading.Thread(target=lambda: asyncio.run(ws_client(a.base, t_end, out)), daemon=True)]
    [t.start() for t in th]
    cpu, gpu = [], []
    psutil.cpu_percent(None)
    while time.perf_counter() < t_end:
        time.sleep(1)
        cpu.append(psutil.cpu_percent(None))
        gpu.append(get("/api/v1/metrics")["system"].get("gpu_util_percent") or 0)
    [t.join(5) for t in th]
    m = get("/api/v1/metrics")
    res = {"transport": a.transport, "seconds": a.seconds, "streams": {}}
    for s in sids:
        ts = [t for t, _ in out[s]]
        g = [(b - c) * 1000 for c, b in zip(ts, ts[1:])]
        res["streams"][s] = {"display_fps": round(len(g) / (ts[-1] - ts[0]), 2) if len(ts) > 1 else 0,
                             "gap_ms_p50": pct(g, 50), "gap_ms_p95": pct(g, 95), "gap_ms_max": pct(g, 100),
                             "kb_per_frame": round(sum(n for _, n in out[s]) / max(1, len(ts)) / 1024, 1)}
    res["system"] = {"cpu_percent_mean": round(sum(cpu) / len(cpu), 1), "cpu_percent_max": max(cpu),
                     "gpu_util_mean": round(sum(gpu) / len(gpu), 1)}
    res["pipeline"] = {k: m[k] for k in ("inferred_fps_total", "mean_batch_size", "model_latency_ms_p50",
                                         "model_latency_ms_p95", "e2e_latency_ms_p50", "e2e_latency_ms_p95")}
    print(json.dumps(res, indent=1))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
