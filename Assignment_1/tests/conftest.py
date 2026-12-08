"""Shared pytest fixtures for Assignment 1 (owner: Agent Q).

`mock_a1_stack` starts the REAL processes of the system with the deterministic MOCK detector:
  1. `python -m src.model_server.server --backend mock --device cpu` (separate gRPC process),
  2. `scripts/run_a1.py --mode mock --source-mode file` with 5 tiny SYNTHETIC local videos,
on free ports with a temporary SQLite DB. Nothing here uses the GPU or real model weights.
Tests using it are marked `integration` and skip cleanly if a prerequisite is missing.
"""
from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
STREAM_IDS = ["CAM01", "CAM02", "CAM03", "CAM04", "CAM05"]


def pytest_configure(config):
    config.addinivalue_line("markers", "integration: starts local processes (mock model server + pipeline/API); "
                                       "skips cleanly if prerequisites are missing")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def port_open(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket() as s:
        s.settimeout(0.3)
        return s.connect_ex((host, port)) == 0


def http_json(url: str, timeout: float = 3.0):
    import httpx
    r = httpx.get(url, timeout=timeout)
    r.raise_for_status()
    return r.json()


def make_synthetic_videos(d: Path, n: int = 5, w: int = 320, h: int = 240, frames: int = 30, fps: int = 10) -> list[Path]:
    """Tiny, clearly SYNTHETIC test videos (coloured frames with text). Returns [] if encoding is unavailable."""
    import cv2
    import numpy as np
    out = []
    for i in range(1, n + 1):
        p = d / f"synthetic_test_av{i}.mp4"
        vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        if not vw.isOpened():
            return []
        for f in range(frames):
            img = np.full((h, w, 3), (40 * i % 255, 80, 120 + f), np.uint8)
            cv2.putText(img, f"SYNTHETIC AV{i} f{f}", (10, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            vw.write(img)
        vw.release()
        cap = cv2.VideoCapture(str(p))
        ok = cap.isOpened() and cap.read()[0]
        cap.release()
        if not ok:
            return []
        out.append(p)
    return out


def _stop(proc: subprocess.Popen | None, sig=signal.SIGINT, timeout: float = 8.0) -> int | None:
    if proc is None or proc.poll() is not None:
        return proc.returncode if proc else None
    try:
        proc.send_signal(sig)
        return proc.wait(timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(5)
        return None


@pytest.fixture(scope="session")
def mock_a1_stack(tmp_path_factory):
    """Yield dict(base_url, grpc_port, api_proc, ms_proc, tmp). Skips if prerequisites are missing."""
    for mod in ("cv2", "grpc", "httpx", "uvicorn"):
        pytest.importorskip(mod)
    if not (ROOT / "scripts" / "run_a1.py").is_file() or not (ROOT / "src" / "model_server" / "server.py").is_file():
        pytest.skip("run_a1.py / model server not present")
    tmp = tmp_path_factory.mktemp("a1stack")
    vids = make_synthetic_videos(tmp)
    if len(vids) != 5:
        pytest.skip("cannot encode synthetic test videos with OpenCV")
    cfg = {"defaults": {"infer_fps": 5, "resize_width": 0, "reconnect_seconds": 1},
           "streams": [{"stream_id": sid, "name": f"SYNTHETIC test {sid}", "source_type": "file_loop",
                        "url": f"rtsp://127.0.0.1:1/unused{i}", "media_file": str(v),
                        "location": {"name": f"test plot {i}"}}
                       for i, (sid, v) in enumerate(zip(STREAM_IDS, vids), start=1)]}
    cfg_path = tmp / "streams.yaml"
    cfg_path.write_text(json.dumps(cfg))  # JSON is valid YAML
    gport, aport = free_port(), free_port()
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "CUDA_VISIBLE_DEVICES": ""}
    ms_log, api_log = open(tmp / "model_server.log", "w"), open(tmp / "run_a1.log", "w")
    ms = subprocess.Popen([sys.executable, "-m", "src.model_server.server", "--backend", "mock", "--device", "cpu",
                           "--port", str(gport)], cwd=ROOT, env=env, stdout=ms_log, stderr=subprocess.STDOUT)
    api = None
    try:
        t0 = time.time()
        while not port_open(gport):
            if ms.poll() is not None or time.time() - t0 > 30:
                pytest.skip(f"mock model server did not start: {(tmp / 'model_server.log').read_text()[-800:]}")
            time.sleep(0.2)
        api = subprocess.Popen([sys.executable, "scripts/run_a1.py", "--mode", "mock", "--source-mode", "file",
                                "--config", str(cfg_path), "--model-target", f"127.0.0.1:{gport}",
                                "--port", str(aport), "--db", str(tmp / "events.db")],
                               cwd=ROOT, env=env, stdout=api_log, stderr=subprocess.STDOUT)
        base = f"http://127.0.0.1:{aport}"
        t0 = time.time()
        while True:
            if api.poll() is not None:
                pytest.fail(f"run_a1 exited rc={api.returncode}: {(tmp / 'run_a1.log').read_text()[-1500:]}")
            if port_open(aport):
                break
            if time.time() - t0 > 40:
                pytest.fail("A1 API did not open its port within 40 s")
            time.sleep(0.3)
        yield {"base_url": base, "grpc_port": gport, "api_proc": api, "ms_proc": ms, "tmp": tmp}
    finally:
        _stop(api)
        _stop(ms, signal.SIGTERM)
        ms_log.close()
        api_log.close()
