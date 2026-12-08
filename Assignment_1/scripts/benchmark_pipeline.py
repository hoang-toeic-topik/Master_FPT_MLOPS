#!/usr/bin/env python
"""End-to-end pipeline benchmark (A1.8): 1 vs 3 vs 5 streams + sustained 5-stream run with one stream restart.

For every run this script starts its OWN processes on free ports (nothing else is touched):
  * the separate gRPC model server (`--backend mock|onnx|torch|onnx-trt`, `--device`, `--half`), unless
    `--model-target host:port` points at an already running one;
  * `scripts/run_a1.py` with the first N streams of the streams config, temporary SQLite DB;
then samples `GET /api/v1/metrics` and `/api/v1/streams` every `--interval` s, discards `--warmup` s, and computes:
per-stream and aggregate inferred FPS (frames_inferred delta / window), p50/p95 model and e2e latency (from the
stored events of the window), drop rate, Queue 1/2 depth (mean/max), batch-size distribution (histogram delta),
CPU/RAM/GPU/VRAM (pipeline-reported system metrics).

Sustained run: 5 streams for `--sustained` s; at 1/3 a restart of `--restart-stream` is triggered
(`--disconnect api`: POST /streams/<id>/reconnect = receiver restart; `--disconnect publisher` (rtsp only):
kill the MediaMTX FFmpeg publisher PID from logs/streaming/ and restart publishers after `--outage` s), and the
other streams' progress during the outage is recorded.

Raw samples + summaries -> reports/benchmarks/pipeline_<tag>_<ts>.json and a summary CSV.
MOCK backend results measure pipeline mechanics only and are labelled `is_mock=true`; they are not model results.

Examples:
  uv run python scripts/benchmark_pipeline.py --backend mock --source-mode file --synthetic --duration 30   # smoke
  uv run python scripts/benchmark_pipeline.py --backend torch --device cuda --half --source-mode file --duration 60
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import signal
import socket
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
import yaml

ROOT = Path(__file__).resolve().parents[1]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def port_open(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) == 0


def pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    v = sorted(values)
    k = (len(v) - 1) * q / 100
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return round(v[lo] + (v[hi] - v[lo]) * (k - lo), 3)


def stop_proc(p: subprocess.Popen | None, sig=signal.SIGINT, timeout: float = 15) -> None:
    if p is None or p.poll() is not None:
        return
    p.send_signal(sig)
    try:
        p.wait(timeout)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait(5)


class ModelServer:
    def __init__(self, a, log_dir: Path):
        self.a, self.proc, self.target = a, None, a.model_target
        self.log = log_dir / "model_server.log"

    def __enter__(self):
        if self.target:
            return self
        port = free_port()
        cmd = [sys.executable, "-m", "src.model_server.server", "--backend", self.a.backend, "--device", self.a.device,
               "--port", str(port), "--max-batch", str(self.a.max_batch)]
        if self.a.backend != "mock":
            cmd += ["--model-dir", self.a.model_dir]
        if self.a.half:
            cmd.append("--half")
        env = {**os.environ}
        if self.a.device == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""
        self.proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=open(self.log, "w"), stderr=subprocess.STDOUT)
        t0 = time.time()
        while not port_open(port):
            if self.proc.poll() is not None or time.time() - t0 > 120:
                raise RuntimeError(f"model server failed: {self.log.read_text()[-1000:]}")
            time.sleep(0.3)
        self.target = f"127.0.0.1:{port}"
        return self

    def __exit__(self, *exc):
        stop_proc(self.proc, signal.SIGINT, 15)


def write_config(n: int, src: Path, out: Path) -> Path:
    cfg = yaml.safe_load(src.read_text())
    cfg["streams"] = cfg["streams"][:n]
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return out


def start_pipeline(a, target: str, cfg: Path, db: Path, log: Path) -> tuple[subprocess.Popen, str]:
    port = free_port()
    mode = "mock" if a.backend == "mock" else a.mode
    cmd = [sys.executable, "scripts/run_a1.py", "--mode", mode, "--source-mode", a.source_mode, "--config", str(cfg),
           "--model-target", target, "--port", str(port), "--db", str(db)]
    if a.synthetic:
        cmd.append("--synthetic")
    if a.simulate_phones:
        cmd.append("--simulate-phones")
    env = {**os.environ, "A1_MAX_BATCH": str(a.max_batch), "A1_BATCH_TIMEOUT_MS": str(a.batch_timeout_ms)}
    p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    t0 = time.time()
    while not port_open(port):
        if p.poll() is not None or time.time() - t0 > 60:
            raise RuntimeError(f"run_a1 failed: {log.read_text()[-1500:]}")
        time.sleep(0.3)
    return p, base


def fetch_events(base: str, since_iso: str, until_iso: str, cap: int = 200_000) -> list[dict]:
    out, cursor = [], None
    while len(out) < cap:
        params = {"since": since_iso, "until": until_iso, "limit": 1000}
        if cursor:
            params["cursor"] = cursor
        r = httpx.get(f"{base}/api/v1/detections", params=params, timeout=10).json()
        out += r["items"]
        cursor = r.get("next_cursor")
        if not cursor:
            break
    return out


def iso_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sample(base: str) -> dict:
    t = time.time()
    m = httpx.get(f"{base}/api/v1/metrics", timeout=5).json()
    s = httpx.get(f"{base}/api/v1/streams", timeout=5).json()["items"]
    return {"t": t, "metrics": m, "streams": s}


def summarize(name: str, n: int, samples: list[dict], events: list[dict], window: tuple[float, float],
              is_mock: bool, extra: dict | None = None) -> dict:
    first, last = samples[0], samples[-1]
    dt = last["t"] - first["t"]
    s0 = {s["stream_id"]: s for s in first["streams"]}
    per = {}
    for s in last["streams"]:
        sid, b = s["stream_id"], s0.get(s["stream_id"], {})
        inf = s["frames_inferred"] - b.get("frames_inferred", 0)
        rec = s["frames_received"] - b.get("frames_received", 0)
        drp = s["frames_dropped"] - b.get("frames_dropped", 0)
        ev = [e for e in events if e["stream_id"] == sid]
        per[sid] = {"inferred_fps": round(inf / dt, 3) if dt > 0 else None, "frames_inferred": inf,
                    "frames_received": rec, "frames_dropped": drp,
                    "drop_rate": round(drp / rec, 4) if rec else None,
                    "e2e_p50_ms": pct([e["e2e_latency_ms"] for e in ev if e.get("e2e_latency_ms") is not None], 50),
                    "e2e_p95_ms": pct([e["e2e_latency_ms"] for e in ev if e.get("e2e_latency_ms") is not None], 95),
                    "status_end": s["status"]}
    h0 = {int(k): v for k, v in first["metrics"].get("batch_size_histogram", {}).items()}
    h1 = {int(k): v for k, v in last["metrics"].get("batch_size_histogram", {}).items()}
    hist = {k: h1[k] - h0.get(k, 0) for k in sorted(h1) if h1[k] - h0.get(k, 0) > 0}
    nb = sum(hist.values())
    q1 = [x["metrics"]["queues"]["queue1_total"] for x in samples if "queues" in x["metrics"]]
    q2 = [x["metrics"]["queues"]["queue2"] for x in samples if "queues" in x["metrics"]]
    sysm = [x["metrics"].get("system", {}) for x in samples]

    def agg(key):
        v = [s[key] for s in sysm if isinstance(s.get(key), (int, float))]
        return {"mean": round(statistics.mean(v), 2), "max": max(v)} if v else None

    model_ms = [e["model_latency_ms"] for e in events if e.get("model_latency_ms") is not None]
    e2e_ms = [e["e2e_latency_ms"] for e in events if e.get("e2e_latency_ms") is not None]
    tot_inf = sum(p["frames_inferred"] for p in per.values())
    tot_rec = sum(p["frames_received"] for p in per.values())
    tot_drp = sum(p["frames_dropped"] for p in per.values())
    return {
        "run": name, "streams": n, "is_mock": is_mock, "window_s": round(dt, 2),
        "events_in_window": len(events),
        "aggregate_inferred_fps": round(tot_inf / dt, 3) if dt > 0 else None,
        "drop_rate": round(tot_drp / tot_rec, 4) if tot_rec else None,
        "model_latency_ms_p50": pct(model_ms, 50), "model_latency_ms_p95": pct(model_ms, 95),
        "e2e_latency_ms_p50": pct(e2e_ms, 50), "e2e_latency_ms_p95": pct(e2e_ms, 95),
        "batch_size_histogram": hist,
        "mean_batch_size": round(sum(k * v for k, v in hist.items()) / nb, 3) if nb else None,
        "queue1_depth": {"mean": round(statistics.mean(q1), 2), "max": max(q1)} if q1 else None,
        "queue2_depth": {"mean": round(statistics.mean(q2), 2), "max": max(q2)} if q2 else None,
        "cpu_percent": agg("cpu_percent"), "ram_used_mb": agg("ram_used_mb"),
        "gpu_util_percent": agg("gpu_util_percent"), "vram_used_mb": agg("vram_used_mb"),
        "per_stream": per, **(extra or {}),
    }


def run_one(a, ms: ModelServer, n: int, name: str, duration: float, work: Path, restart: bool = False) -> tuple[dict, list]:
    cfg = write_config(n, Path(a.config), work / f"streams_{name}.yaml")
    proc, base = start_pipeline(a, ms.target, cfg, work / f"{name}.db", work / f"run_a1_{name}.log")
    samples, extra = [], {}
    try:
        health = httpx.get(f"{base}/health", timeout=5).json()
        is_mock = bool(health.get("model_is_mock", a.backend == "mock"))
        time.sleep(a.warmup)
        t_start, since = time.time(), iso_now()
        restart_at = t_start + duration / 3 if restart else None
        outage_end = None
        while time.time() - t_start < duration:
            samples.append(sample(base))
            if restart_at and time.time() >= restart_at:
                restart_at = None
                extra["restart"] = do_restart(a, base, samples[-1])
                outage_end = time.time() + a.outage
            if outage_end and time.time() >= outage_end:
                outage_end = None
                if a.disconnect == "publisher":
                    subprocess.run(["bash", "scripts/start_streams.sh", *a.stream_args.split()], cwd=ROOT, check=False)
                extra["restart"]["during_outage"] = outage_progress(extra["restart"]["before"], sample(base), a.restart_stream)
            time.sleep(a.interval)
        samples.append(sample(base))
        until = iso_now()
        if "restart" in extra:
            extra["restart"]["stream_status_end"] = next(
                (s["status"] for s in samples[-1]["streams"] if s["stream_id"] == a.restart_stream), None)
            extra["restart"].pop("before", None)
        events = fetch_events(base, since, until)
        summ = summarize(name, n, samples, events, (t_start, time.time()), is_mock, extra)
        summ.update({"backend": a.backend, "device": a.device, "half": a.half, "source_mode": a.source_mode,
                     "synthetic": a.synthetic, "model_id": health.get("model_id")})
        return summ, samples
    finally:
        stop_proc(proc)


def do_restart(a, base: str, before: dict) -> dict:
    info = {"stream_id": a.restart_stream, "method": a.disconnect, "at": iso_now(),
            "before": {s["stream_id"]: s["frames_inferred"] for s in before["streams"]}}
    if a.disconnect == "publisher":
        path = {"CAM01": "av1", "CAM02": "av2", "CAM03": "av3", "CAM04": "phone1", "CAM05": "phone2"}[a.restart_stream]
        pidf = ROOT / "logs" / "streaming" / f"pub_{path}.pid"
        if pidf.exists():
            try:
                os.kill(int(pidf.read_text().strip()), signal.SIGTERM)
                info["killed_publisher"] = str(pidf)
            except (ProcessLookupError, ValueError) as e:
                info["error"] = str(e)
        else:
            info["error"] = f"pid file not found: {pidf}"
    else:
        r = httpx.post(f"{base}/api/v1/streams/{a.restart_stream}/reconnect", timeout=5)
        info["http_status"] = r.status_code
    return info


def outage_progress(before: dict, now: dict, sid: str) -> dict:
    prog = {s["stream_id"]: s["frames_inferred"] - before.get(s["stream_id"], 0) for s in now["streams"]}
    others = {k: v for k, v in prog.items() if k != sid}
    return {"frames_inferred_delta": prog, "other_streams_continued": all(v > 0 for v in others.values())}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--streams", default="1,3,5", help="stream counts to compare")
    ap.add_argument("--duration", type=float, default=60, help="measured seconds per stream-count run")
    ap.add_argument("--sustained", type=float, default=None, help="sustained 5-stream run seconds (default 2*duration; 0=skip)")
    ap.add_argument("--warmup", type=float, default=8)
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--backend", default="mock", choices=["mock", "onnx", "torch", "onnx-trt", "openvino"])
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--model-dir", default="models/current")
    ap.add_argument("--model-target", default=None, help="use an already running model server")
    ap.add_argument("--mode", default="simulated", choices=["simulated", "real"], help="run_a1 mode for real backends")
    ap.add_argument("--source-mode", default="file", choices=["file", "rtsp"])
    ap.add_argument("--synthetic", action="store_true", help="use media/synthetic_avN.mp4 (SYNTHETIC)")
    ap.add_argument("--simulate-phones", action="store_true")
    ap.add_argument("--config", default=str(ROOT / "config" / "streams.yaml"))
    ap.add_argument("--max-batch", type=int, default=5)
    ap.add_argument("--batch-timeout-ms", type=float, default=40)
    ap.add_argument("--restart-stream", default="CAM03")
    ap.add_argument("--disconnect", default="api", choices=["api", "publisher"])
    ap.add_argument("--outage", type=float, default=5.0)
    ap.add_argument("--stream-args", default="", help="args for start_streams.sh when restarting publishers")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out-dir", default=str(ROOT / "reports" / "benchmarks"))
    a = ap.parse_args()
    if a.source_mode == "file" and a.backend == "mock" and not a.synthetic:
        a.synthetic = True  # mock smoke runs only on labelled synthetic media
    sustained = 2 * a.duration if a.sustained is None else a.sustained
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = a.tag or f"{a.backend}-{a.device}{'-fp16' if a.half else ''}"
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    work = ROOT / "logs" / "benchmarks" / f"{tag}_{ts}"
    work.mkdir(parents=True, exist_ok=True)

    result = {"tool": "benchmark_pipeline.py", "started_at": iso_now(), "args": vars(a), "runs": [], "raw": {},
              "definitions": {
                  "inferred_fps": "frames_inferred delta / measured window (after warm-up)",
                  "latency": "model_latency_ms / e2e_latency_ms from stored DetectionEvents in the window; "
                             "e2e = inferred_at - captured_at",
                  "drop_rate": "frames_dropped delta / frames_received delta (sampled frames)",
                  "batch_size_histogram": "delta of pipeline batch histogram in the window",
                  "note": "MOCK backend => pipeline mechanics only, not model performance"}}
    with ModelServer(a, work) as ms:
        for n in [int(x) for x in a.streams.split(",") if x]:
            print(f"[bench] {n} stream(s) for {a.duration}s (+{a.warmup}s warm-up) backend={a.backend}", flush=True)
            s, raw = run_one(a, ms, n, f"streams_{n}", a.duration, work)
            result["runs"].append(s)
            result["raw"][s["run"]] = raw
            print(f"[bench]   aggregate {s['aggregate_inferred_fps']} FPS, e2e p95 {s['e2e_latency_ms_p95']} ms, "
                  f"drop {s['drop_rate']}, batches {s['batch_size_histogram']}", flush=True)
        if sustained > 0:
            print(f"[bench] sustained 5 streams for {sustained}s with restart of {a.restart_stream}", flush=True)
            s, raw = run_one(a, ms, 5, "sustained_5", sustained, work, restart=True)
            result["runs"].append(s)
            result["raw"][s["run"]] = raw
            print(f"[bench]   aggregate {s['aggregate_inferred_fps']} FPS; restart: {s.get('restart')}", flush=True)
    result["finished_at"] = iso_now()
    jp = out / f"pipeline_{tag}_{ts}.json"
    jp.write_text(json.dumps(result, indent=1, default=str))
    cp = out / f"pipeline_{tag}_{ts}.csv"
    cols = ["run", "streams", "is_mock", "backend", "device", "half", "source_mode", "synthetic", "window_s",
            "aggregate_inferred_fps", "drop_rate", "model_latency_ms_p50", "model_latency_ms_p95",
            "e2e_latency_ms_p50", "e2e_latency_ms_p95", "mean_batch_size", "batch_size_histogram",
            "queue1_depth", "queue2_depth", "cpu_percent", "ram_used_mb", "gpu_util_percent", "vram_used_mb"]
    with open(cp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols + ["per_stream_fps"], extrasaction="ignore")
        w.writeheader()
        for r in result["runs"]:
            row = {k: (json.dumps(r.get(k)) if isinstance(r.get(k), dict) else r.get(k)) for k in cols}
            row["per_stream_fps"] = json.dumps({k: v["inferred_fps"] for k, v in r["per_stream"].items()})
            w.writerow(row)
    print(f"[bench] wrote {jp}\n[bench] wrote {cp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
