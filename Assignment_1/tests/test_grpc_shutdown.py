import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_server_exits_cleanly_on_signal(sig):
    port = _free_port()
    p = subprocess.Popen([sys.executable, "-m", "src.model_server.server", "--backend", "mock", "--port", str(port)],
                         cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         env={**os.environ, "PYTHONUNBUFFERED": "1"})
    try:
        deadline = time.time() + 20
        line = ""
        while time.time() < deadline:
            line = p.stdout.readline()
            if line.startswith("READY") or not line:
                break
        assert line.startswith("READY"), f"server did not start: {line!r}"
        t0 = time.time()
        p.send_signal(sig)
        assert p.wait(timeout=5) == 0
        assert time.time() - t0 < 5
    finally:
        if p.poll() is None:
            p.kill()
