import shutil
import subprocess
import threading
import time

import pytest

from src.streaming.config import StreamConfig
from src.streaming.receiver import StreamReceiver

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg required")


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    out = tmp_path_factory.mktemp("media") / "synthetic_test.mp4"
    subprocess.run(["nice", "-n", "19", "ffmpeg", "-loglevel", "error", "-y", "-threads", "1", "-f", "lavfi",
                    "-i", "testsrc2=size=320x180:rate=20:duration=2", "-c:v", "libx264", "-preset",
                    "ultrafast", "-pix_fmt", "yuv420p", str(out)], check=True)
    return out


def _cfg(url, **kw):
    return StreamConfig(stream_id="T1", name="test", source_type="file_loop", url=url, **kw)


def test_receiver_local_file(clip):
    got, lock = [], threading.Lock()

    def sink(p):
        with lock:
            got.append(p)
        return True

    r = StreamReceiver(_cfg(clip.as_uri(), infer_fps=5, resize_width=160), sink)
    r.start()
    time.sleep(3.0)  # > clip length: exercises looping
    t0 = time.monotonic()
    r.stop()
    assert time.monotonic() - t0 < 2.0 and not r.is_alive()
    st = r.status
    assert st["status"] == "stopped" and st["last_error"] is None
    ids = [p.frame_id for p in got]
    assert ids == sorted(ids) and len(set(ids)) == len(ids) and ids[0] == 1
    assert 10 <= len(got) <= 20, len(got)  # ~5 fps over ~3 s
    assert st["frames_received"] > st["frames_sampled"] == len(got)
    p = got[0]
    assert p.image.shape[:2] == (90, 160)
    assert (p.original_width, p.original_height) == (320, 180)
    assert p.scale_to_original == (2.0, 2.0)
    assert p.captured_at.tzinfo is not None and p.monotonic_ts > 0


def test_receiver_counts_drops(clip):
    r = StreamReceiver(_cfg(str(clip), infer_fps=10, resize_width=0), lambda p: False)
    r.start(); time.sleep(1.0); r.stop()
    st = r.status
    assert st["frames_sampled"] > 0 and st["frames_dropped"] == st["frames_sampled"]


def test_reconnect_on_bad_url():
    r = StreamReceiver(_cfg("file:///nonexistent/definitely_missing.mp4", reconnect_seconds=0.1),
                       lambda p: True)
    r.start()
    time.sleep(1.0)
    st = r.status
    assert st["status"] == "reconnecting" and st["reconnects"] >= 1 and st["last_error"]
    t0 = time.monotonic(); r.stop()
    assert time.monotonic() - t0 < 2.0 and r.status["status"] == "stopped"
