#!/usr/bin/env python
"""Start the A1 pipeline (receivers -> Q1 -> batch gRPC -> Q2 -> renderer) + FastAPI/dashboard.

Examples:
  uv run python scripts/run_a1.py --mode mock --source-mode file          # mock model server must be running
  uv run python scripts/run_a1.py --mode simulated --source-mode rtsp     # real model + MediaMTX loops
  uv run python scripts/run_a1.py --api-only                              # serve stored events only
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.settings import Settings  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["mock", "simulated", "real"], default=os.environ.get("A1_MODE", "mock"))
    ap.add_argument("--source-mode", choices=["file", "rtsp"], default="rtsp",
                    help="file = read local media files directly (no MediaMTX); rtsp = MediaMTX/phone URLs")
    ap.add_argument("--synthetic", action="store_true",
                    help="with --source-mode file: use S's media/synthetic_avN.mp4 (labeled synthetic, pipeline tests only)")
    ap.add_argument("--simulate-phones", action="store_true", help="phone streams use fallback media (simulated)")
    ap.add_argument("--config", help="streams yaml (default config/streams.yaml)")
    ap.add_argument("--model-target", help="gRPC target (default MODEL_GRPC_TARGET or 127.0.0.1:50051)")
    ap.add_argument("--host"), ap.add_argument("--port", type=int)
    ap.add_argument("--db")
    ap.add_argument("--api-only", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    ov = {"mode": a.mode}
    if a.config: ov["streams_config"] = Path(a.config)
    if a.model_target: ov["model_grpc_target"] = a.model_target
    if a.host: ov["api_host"] = a.host
    if a.port: ov["api_port"] = a.port
    if a.db: ov["db_path"] = Path(a.db)
    s = Settings.from_env(**ov)

    import cv2
    import uvicorn
    cv2.setNumThreads(2)  # many small images in parallel threads: a pool per call only adds contention
    from src.api.main import create_app
    from src.pipeline.app import PipelineApp, StartupError
    from src.pipeline.store import EventStore

    runtime = None
    if a.api_only:
        store = EventStore(s.db_path, s.retention_days, s.retention_max_events)
    else:
        runtime = PipelineApp(s, source_mode=a.source_mode, synthetic=a.synthetic,
                              simulate_phones=a.simulate_phones)
        try:
            runtime.start()
        except StartupError as e:
            logging.error("REFUSING TO START: %s", e)
            runtime.stop(1.0)
            return 2
        store = runtime.store
    app = create_app(store, runtime, s)
    if s.api_host not in ("127.0.0.1", "localhost", "::1"):
        logging.warning("API bound to %s (non-localhost). Put it behind a reverse proxy/firewall.", s.api_host)
    try:
        uvicorn.run(app, host=s.api_host, port=s.api_port, log_level="warning",
                    ws_per_message_deflate=False,  # frames are JPEG already; deflate only burns CPU
                    timeout_graceful_shutdown=3)   # live MJPEG/WebSocket viewers never finish by themselves
    finally:
        if runtime:
            runtime.stop()
            logging.info("pipeline stopped cleanly")
    return 0


if __name__ == "__main__":
    sys.exit(main())
