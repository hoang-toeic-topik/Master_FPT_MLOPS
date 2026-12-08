#!/usr/bin/env python3
"""ffprobe each MediaMTX path; print JSON. Usage: uv run python scripts/stream_health.py [--host H] [--paths av1,av2,...]
Host defaults to $MEDIAMTX_HOST or 127.0.0.1. Exit code 1 if any path is down."""
import argparse, json, os, subprocess, sys

ap = argparse.ArgumentParser()
ap.add_argument("--host", default=os.environ.get("MEDIAMTX_HOST", "127.0.0.1"))
ap.add_argument("--port", default="8554")
ap.add_argument("--paths", default="av1,av2,av3,phone1,phone2")
ap.add_argument("--timeout", type=float, default=8.0)
a = ap.parse_args()
res = {}
for p in a.paths.split(","):
    url = f"rtsp://{a.host}:{a.port}/{p}"
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-rtsp_transport", "tcp", "-select_streams", "v:0",
                            "-show_entries", "stream=codec_name,width,height,avg_frame_rate", "-of", "json", url],
                           capture_output=True, text=True, timeout=a.timeout)
        st = (json.loads(r.stdout or "{}").get("streams") or [None])[0]
        res[p] = {"url": url, "up": bool(st), "stream": st, "error": None if st else r.stderr.strip()[-200:]}
    except subprocess.TimeoutExpired:
        res[p] = {"url": url, "up": False, "stream": None, "error": "timeout"}
print(json.dumps(res, indent=2))
sys.exit(0 if all(v["up"] for v in res.values()) else 1)
