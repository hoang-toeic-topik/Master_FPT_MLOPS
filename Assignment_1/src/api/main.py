"""A1 FastAPI app: contract endpoints (contracts/README.md v1.0.0) + MJPEG + dashboard static files."""
from __future__ import annotations

import asyncio
import re
import time
from datetime import datetime, timedelta, timezone
from typing import Optional
from urllib.parse import urlparse

from fastapi import FastAPI, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from src.common.settings import Settings
from src.pipeline.store import EventStore, parse_iso_us

_REL = re.compile(r"^-(\d+(?:\.\d+)?)([smhd])$")
_UNIT = {"s": 1, "m": 60, "h": 3600, "d": 86400}


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status, self.code, self.message = status, code, message


def parse_time(v: Optional[str], name: str, now: datetime | None = None) -> Optional[int]:
    if v is None or v == "":
        return None
    now = now or datetime.now(timezone.utc)
    m = _REL.match(v.strip())
    if m:
        return int((now - timedelta(seconds=float(m.group(1)) * _UNIT[m.group(2)])).timestamp() * 1e6)
    try:
        return parse_iso_us(v.strip())
    except ValueError:
        raise ApiError(400, "INVALID_ARGUMENT", f"{name}: expected ISO-8601 UTC or relative like -30m, got {v!r}")


def create_app(store: EventStore, runtime=None, settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    app = FastAPI(title="AgriVision A1 API", version="1.0.0")
    app.state.store, app.state.runtime, app.state.settings = store, runtime, settings

    def err(status, code, msg):
        return JSONResponse({"error": {"code": code, "message": msg}}, status_code=status)

    @app.exception_handler(ApiError)
    async def _api_err(_, e: ApiError):
        return err(e.status, e.code, e.message)

    @app.exception_handler(RequestValidationError)
    async def _val_err(_, e: RequestValidationError):
        msg = "; ".join(f"{'.'.join(str(x) for x in d['loc'])}: {d['msg']}" for d in e.errors())
        return err(400, "INVALID_ARGUMENT", msg)

    @app.exception_handler(StarletteHTTPException)
    async def _http_err(_, e: StarletteHTTPException):
        code = {404: "NOT_FOUND", 400: "INVALID_ARGUMENT", 405: "INVALID_ARGUMENT", 503: "UNAVAILABLE"}.get(
            e.status_code, "INTERNAL")
        return err(e.status_code, code, str(e.detail))

    @app.exception_handler(Exception)
    async def _any(_, e: Exception):
        return err(500, "INTERNAL", f"{type(e).__name__}: {e}")

    def known_streams() -> list[str]:
        if runtime is not None:
            return [s["stream_id"] for s in runtime.stream_statuses()]
        return store.stream_ids()

    @app.get("/health")
    def health():
        h = runtime.health() if runtime else {"mode": settings.mode, "model_id": None, "model_loaded": False}
        return {"status": "ok", **h, "time": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")}

    @app.get("/api/v1/streams")
    def streams():
        if runtime is not None:
            return {"items": runtime.stream_statuses()}
        return {"items": [{"stream_id": s, "name": s, "source_type": None, "source_mode": None, "url_redacted": "",
                           "status": "stopped", "last_capture_at": None, "last_inference_at": None,
                           "frames_received": 0, "frames_inferred": 0, "frames_dropped": 0, "inferred_fps": 0.0,
                           "location": None} for s in store.stream_ids()]}

    @app.get("/api/v1/detections")
    def detections(stream_id: Optional[str] = None, class_name: Optional[str] = None,
                   since: Optional[str] = None, until: Optional[str] = None,
                   min_confidence: Optional[float] = Query(None, ge=0, le=1),
                   limit: int = Query(100, ge=1, le=1000), cursor: Optional[str] = None,
                   only_with_detections: bool = False):
        s_us, u_us = parse_time(since, "since"), parse_time(until, "until")
        if s_us is not None and u_us is not None and s_us > u_us:
            raise ApiError(400, "INVALID_ARGUMENT", "since must be <= until")
        try:
            items, nxt = store.query(stream_id=stream_id, class_name=class_name, since_us=s_us, until_us=u_us,
                                     min_confidence=min_confidence, limit=limit, cursor=cursor,
                                     only_with_detections=only_with_detections)
        except (ValueError, UnicodeDecodeError) as e:
            raise ApiError(400, "INVALID_ARGUMENT", f"invalid cursor: {e}")
        return {"items": items, "next_cursor": nxt, "count": len(items)}

    @app.get("/api/v1/detections/aggregate")
    def aggregate(since: Optional[str] = None, until: Optional[str] = None, stream_id: Optional[str] = None,
                  bucket_seconds: int = Query(60, ge=1, le=86400),
                  incident_gap_seconds: float = Query(10, ge=0, le=86400)):
        now = datetime.now(timezone.utc)
        u_us = parse_time(until, "until", now) or int(now.timestamp() * 1e6)
        s_us = parse_time(since, "since", now)
        if s_us is None:
            s_us = u_us - 3600 * 1_000_000
        if s_us > u_us:
            raise ApiError(400, "INVALID_ARGUMENT", "since must be <= until")
        return store.aggregate(since_us=s_us, until_us=u_us, stream_id=stream_id, bucket_seconds=bucket_seconds,
                               incident_gap_seconds=incident_gap_seconds)

    @app.get("/api/v1/metrics")
    def metrics():
        if runtime is None:
            raise ApiError(503, "UNAVAILABLE", "pipeline not running (API-only mode)")
        return runtime.metrics_snapshot()

    def frame_store():
        fs = getattr(runtime, "frames", None)
        if fs is None:
            raise ApiError(503, "UNAVAILABLE", "pipeline not running")
        return fs

    def check_stream(sid):
        if sid not in known_streams():
            raise ApiError(404, "NOT_FOUND", f"unknown stream_id {sid}")

    @app.get("/api/v1/streams/{stream_id}/snapshot.jpg")
    def snapshot(stream_id: str):
        check_stream(stream_id)
        f = frame_store().get(stream_id)
        if not f:
            raise ApiError(503, "UNAVAILABLE", f"no rendered frame yet for {stream_id}")
        return Response(f[1], media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/v1/streams/{stream_id}/mjpeg")
    async def mjpeg(stream_id: str, request: Request):
        check_stream(stream_id)
        fs = frame_store()
        period = 1.0 / max(0.5, settings.mjpeg_max_fps)

        async def gen():
            last, due = -1, 0.0
            with fs.viewer():
                while not await request.is_disconnected():
                    f = fs.get(stream_id)
                    now = time.perf_counter()
                    if f and f[0] != last and now >= due:
                        last, due = f[0], now + period * 0.8  # 0.8: do not alias with the source rate
                        yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                               + str(len(f[1])).encode() + b"\r\n\r\n" + f[1] + b"\r\n")
                    await asyncio.sleep(0.01)

        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame",
                                 headers={"Cache-Control": "no-store"})

    @app.websocket("/api/v1/ws/frames")
    async def ws_frames(ws: WebSocket):
        """All streams on one socket. Message = [1 byte id length][stream_id][JPEG].
        One connection instead of one per camera (browsers allow only 6 HTTP/1.1 connections per host).
        A slow client skips to the newest frame instead of building up delay."""
        origin = ws.headers.get("origin")
        fs = getattr(runtime, "frames", None)
        if fs is None or (origin and urlparse(origin).netloc != ws.headers.get("host")):
            await ws.close(code=1008)  # browsers do not apply CORS to WebSockets: refuse other sites
            return
        await ws.accept()
        loop, wake, dirty = asyncio.get_running_loop(), asyncio.Event(), {}

        def mark(sid):
            dirty[sid] = True
            wake.set()

        def on_change(sid):  # display thread -> event loop
            if not loop.is_closed():
                loop.call_soon_threadsafe(mark, sid)

        async def send():
            while True:
                await wake.wait()
                wake.clear()
                while dirty:
                    sid = next(iter(dirty))  # oldest first, so a slow client cannot starve a camera
                    del dirty[sid]
                    f, key = fs.get(sid), sid.encode()
                    await ws.send_bytes(bytes([len(key)]) + key + f[1])

        async def until_closed():
            while True:
                await ws.receive_text()

        with fs.viewer(on_change):
            tasks = [asyncio.create_task(send()), asyncio.create_task(until_closed())]
            try:
                done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for t in done:
                    if t.exception() and not isinstance(t.exception(), (WebSocketDisconnect, RuntimeError)):
                        raise t.exception()
            finally:
                for t in tasks:
                    t.cancel()

    @app.post("/api/v1/streams/{stream_id}/reconnect")
    def reconnect(stream_id: str, request: Request):
        host = request.client.host if request.client else ""
        if host not in settings.reconnect_allowed_hosts:
            raise ApiError(403, "PERMISSION_DENIED", "reconnect is allowed from localhost only")
        check_stream(stream_id)
        if runtime is None or not runtime.reconnect(stream_id):
            raise ApiError(503, "UNAVAILABLE", f"reconnect not supported for {stream_id}")
        return {"stream_id": stream_id, "reconnect": "requested"}

    if settings.web_dir.is_dir():
        app.mount("/", StaticFiles(directory=str(settings.web_dir), html=True), name="web")
    return app
