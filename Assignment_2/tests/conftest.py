"""Shared pytest fixtures for Assignment 2 (owner: Agent Q).

- Forces the deterministic test planner (no LLM calls) and disables Langfuse/trace-file side effects for tests.
- `live_a1` (integration): uses A1 at $A1_BASE_URL if it is reachable; otherwise starts the Assignment_1 MOCK stack
  (separate mock gRPC model server + pipeline/API on 5 SYNTHETIC local videos) with A1's own virtualenv, and stops
  it afterwards. Skips cleanly if Assignment_1 or its venv is missing. Results are MOCK, never real detections.
"""
from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
A1_ROOT = Path(os.getenv("A1_REPO", ROOT.parent / "Assignment_1"))
A1_PY = A1_ROOT / ".venv" / "bin" / "python"
STREAM_IDS = ["CAM01", "CAM02", "CAM03", "CAM04", "CAM05"]


def pytest_configure(config):
    config.addinivalue_line("markers", "integration: needs a running (or startable) Assignment_1 instance; "
                                       "skips cleanly if prerequisites are missing")


@pytest.fixture(autouse=True)
def _deterministic_env(monkeypatch):
    if os.getenv("A2_TEST_USE_CONFIGURED_LLM") != "1":
        monkeypatch.setenv("LLM_PROVIDER", "none")
    monkeypatch.setenv("A2_TRACING_DISABLED", os.getenv("A2_TEST_TRACING_DISABLED", "1"))


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _port_open(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _healthy(base: str) -> bool:
    import httpx
    try:
        return httpx.get(f"{base}/health", timeout=2).status_code == 200
    except Exception:
        return False


def _stop(p, sig=signal.SIGINT, timeout=10.0):
    if p is None or p.poll() is not None:
        return
    p.send_signal(sig)
    try:
        p.wait(timeout)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait(5)


_MAKE_VIDEOS = r"""
import sys, cv2, numpy as np
d = sys.argv[1]
for i in range(1, 6):
    p = f"{d}/synthetic_test_av{i}.mp4"
    vw = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
    assert vw.isOpened()
    for f in range(30):
        img = np.full((240, 320, 3), (40 * i % 255, 80, 120 + f), np.uint8)
        cv2.putText(img, f"SYNTHETIC AV{i}", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        vw.write(img)
    vw.release()
    print(p)
"""


@pytest.fixture(scope="session")
def live_a1(tmp_path_factory):
    """Yield base URL of a live A1 instance (existing at $A1_BASE_URL, or a MOCK stack started here)."""
    pytest.importorskip("httpx")
    env_url = os.getenv("A1_BASE_URL")
    if env_url and _healthy(env_url):
        yield {"base_url": env_url.rstrip("/"), "started": False}
        return
    if not (A1_PY.exists() and (A1_ROOT / "scripts" / "run_a1.py").is_file()):
        pytest.skip(f"A1 not reachable and Assignment_1 venv/scripts not found at {A1_ROOT}")
    tmp = tmp_path_factory.mktemp("a1mock")
    r = subprocess.run([str(A1_PY), "-c", _MAKE_VIDEOS, str(tmp)], capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        pytest.skip(f"cannot create synthetic videos with A1 venv: {r.stderr[-300:]}")
    vids = r.stdout.split()
    cfg = {"defaults": {"infer_fps": 5, "resize_width": 0, "reconnect_seconds": 1},
           "streams": [{"stream_id": sid, "name": f"SYNTHETIC test {sid}", "source_type": "file_loop",
                        "url": f"rtsp://127.0.0.1:1/unused{i}", "media_file": v}
                       for i, (sid, v) in enumerate(zip(STREAM_IDS, vids), start=1)]}
    (tmp / "streams.yaml").write_text(json.dumps(cfg))
    gport, aport = _free_port(), _free_port()
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONUNBUFFERED": "1"}
    env.pop("VIRTUAL_ENV", None)
    log1, log2 = open(tmp / "ms.log", "w"), open(tmp / "a1.log", "w")
    ms = subprocess.Popen([str(A1_PY), "-m", "src.model_server.server", "--backend", "mock", "--device", "cpu",
                           "--port", str(gport)], cwd=A1_ROOT, env=env, stdout=log1, stderr=subprocess.STDOUT)
    api = None
    try:
        t0 = time.time()
        while not _port_open(gport):
            if ms.poll() is not None or time.time() - t0 > 30:
                pytest.skip("A1 mock model server failed to start")
            time.sleep(0.2)
        api = subprocess.Popen([str(A1_PY), "scripts/run_a1.py", "--mode", "mock", "--source-mode", "file",
                                "--config", str(tmp / "streams.yaml"), "--model-target", f"127.0.0.1:{gport}",
                                "--port", str(aport), "--db", str(tmp / "events.db")],
                               cwd=A1_ROOT, env=env, stdout=log2, stderr=subprocess.STDOUT)
        base = f"http://127.0.0.1:{aport}"
        t0 = time.time()
        while not _healthy(base):
            if api.poll() is not None or time.time() - t0 > 40:
                pytest.skip(f"A1 mock API failed to start: {(tmp / 'a1.log').read_text()[-500:]}")
            time.sleep(0.3)
        # let every stream produce some events
        import httpx
        t0 = time.time()
        while time.time() - t0 < 30:
            items = httpx.get(f"{base}/api/v1/streams", timeout=3).json()["items"]
            if len(items) == 5 and all(s["frames_inferred"] >= 5 for s in items):
                break
            time.sleep(0.5)
        yield {"base_url": base, "started": True}
    finally:
        _stop(api)
        _stop(ms, signal.SIGTERM)
        log1.close()
        log2.close()
