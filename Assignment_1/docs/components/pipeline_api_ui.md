# Pipeline, API and dashboard (Agent U)

## Data flow
```
StreamReceiver x5 (src/streaming, Agent S)  --sink(FramePacket)-->  Queue 1 (src/pipeline/queues.py: StreamBuffers)
  -> PredictionWorker (src/pipeline/worker.py)  --1 PredictBatch gRPC per batch-->  model server (src/model_server, Agent M)
  -> Queue 2 (DropOldestQueue) -> RendererWorker -> FrameStore (latest JPEG per stream) -> MJPEG / snapshot
  -> EventStore (src/pipeline/store.py, SQLite WAL, async writer) -> /api/v1/detections* -> dashboard, Assignment 2
```
Orchestrated by `PipelineApp` in `src/pipeline/app.py`, started by `scripts/run_a1.py`.

## Queue 1 and the scheduler
- One bounded deque per stream (`A1_Q1_PER_STREAM`, default 2). `put()` never blocks; when the buffer is full the **oldest** frame is dropped (`dropped_overflow`).
- Frames older than `A1_Q1_MAX_AGE_S` (default 1.0 s, measured from capture `perf_counter`) are dropped at dequeue (`dropped_stale`).
- `get_batch(max_batch, timeout)`: waits for the first frame, then up to `A1_BATCH_TIMEOUT_MS` (default 40 ms) for the batch to reach `A1_MAX_BATCH` (default 5). Frames are taken **round-robin**, one per stream per round, with a rotating start index. Each stream has its own buffer, so a stalled stream has an empty buffer and never blocks the others.

## Prediction worker
- One `predict_batch(packets)` call (= one gRPC `PredictBatch`) per batch; the batch-size histogram is recorded.
- Per-item association: results are checked against the request by `(stream_id, frame_id)` at the same index. Mismatches are re-matched by key and counted in `association_errors`; unmatched items are dropped.
- If the RPC fails or times out (`A1_MODEL_TIMEOUT_S`), the batch is dropped, `inference_errors` is counted per stream and the worker backs off 200 ms. Ingestion is never blocked.
- `source_mode` on events: a mock model always gives `mock`. With a real model, the value comes from ingestion: `simulated` for file loops (and simulated phones) and `real` for phone/RTSP cameras.
- Startup guard: in `--mode real|simulated` the app **refuses to start** (exit code 2) if the model server is unreachable or reports `is_mock=true`.

## Renderer
Draws boxes in original-frame coordinates scaled to the display size, the original class name and confidence, and a colored banner `MOCK|SIMULATED|REAL | CAMxx #frame | n boxes | model_id`. Frames without boxes say "no detections (NOT proof of healthy plants)". The latest JPEG is kept per stream.

## Metrics (`GET /api/v1/metrics`)
- Per stream: received, sampled, inferred, dropped (overflow / stale / errors, plus receiver sink drops), inferred FPS (10 s window), model and e2e latency p50/p95.
- Global: batches, current and mean batch size, `batch_size_histogram`, latency p50/p95, render ms, queue depths (Q1 per stream, Q2, event writer), and system stats (CPU, RAM, process RSS via psutil; GPU utilisation and VRAM via pynvml, shown as `unavailable` if there is no NVIDIA GPU).
- Definitions: *received* = frames decoded by the receiver; *sampled* = frames passed to the pipeline at `infer_fps`; *inferred* = frames with a model result; e2e latency = model-result time minus capture time. `display_fps` in `/api/v1/streams` is the live-view rate, which is separate from the inferred FPS (see *Live view*).

## Live view (`src/pipeline/display.py`)
The model sees `infer_fps` frames per stream (5), but the dashboard plays the video at the source rate, up to `A1_DISPLAY_FPS` (25).
Receivers pass every decoded frame to `DisplayHub`; each stream has a playout buffer of `A1_DISPLAY_DELAY_S` (0.45 s) and a paced clock, and each frame gets the prediction nearest in time (within 0.6 s), so between two inferred frames the boxes are held, not tracked.
Frames are resized to `A1_DISPLAY_WIDTH` (640). With no viewer the hub drops to 1 fps. `A1_DISPLAY_FPS=0` shows only inferred frames (old behaviour).
Measure it with `scripts/measure_smoothness.py --seconds 60 --transport ws`.

## Event store
- SQLite WAL at `A1_DB_PATH` (default `data/a1_events.db`). Table `events` holds the full event JSON and is indexed on `(stream_id, captured_us)` and `captured_us`. Table `dets` holds one row per box and is indexed on `(class_name, captured_us)` and `(stream_id, captured_us)`.
- Retention runs every 60 s: delete events older than `A1_RETENTION_DAYS` (default 7) and keep at most `A1_RETENTION_MAX_EVENTS` (default 2,000,000).

## HTTP API (contract: `contracts/README.md` v1.0.0)
| Method | Path | Notes |
|---|---|---|
| GET | `/health` | `status, mode, model_id, model_loaded, model_is_mock, time` |
| GET | `/api/v1/streams` | StreamStatus items (+ extras: frames_sampled, reconnects, last_error, queue1_depth) |
| GET | `/api/v1/detections` | filters `stream_id, class_name, since, until, min_confidence, only_with_detections`, `limit` ≤ 1000, opaque `cursor`; DESC by `captured_at`. `count` = items in this page. With `class_name`/`min_confidence`, only events with ≥1 matching box are returned and their `detections` are trimmed to matching boxes. |
| GET | `/api/v1/detections/aggregate` | `since` (default −1 h), `until` (default now), `stream_id`, `bucket_seconds`, `incident_gap_seconds`; boxes / frames / incidents / mean / max confidence per stream and class, plus time buckets and definitions |
| GET | `/api/v1/metrics` | 503 UNAVAILABLE in `--api-only` mode |
| WS | `/api/v1/ws/frames` | all streams on one socket; message = `[1 byte id length][stream_id][JPEG]`; slow clients skip to the newest frame; cross-origin pages are refused (1008) |
| GET | `/api/v1/streams/{id}/mjpeg` | `multipart/x-mixed-replace`, capped by `A1_MJPEG_MAX_FPS` |
| GET | `/api/v1/streams/{id}/snapshot.jpg` | 503 until the first rendered frame |
| POST | `/api/v1/streams/{id}/reconnect` | localhost only (403 `PERMISSION_DENIED` otherwise); stops the receiver and starts a fresh one with the same config (frame_id restarts) |

Times are ISO-8601 UTC or relative (`-30s`, `-30m`, `-2h`, `-7d`). Errors use `{"error":{"code","message"}}` with codes INVALID_ARGUMENT (400), PERMISSION_DENIED (403), NOT_FOUND (404), UNAVAILABLE (503) and INTERNAL (500).
**Incident** = consecutive frames of the same `(stream_id, class_name)` with gaps ≤ `incident_gap_seconds`. It is not a verified count of unique pests.

## Dashboard (`web/`, served at `/`)
Plain HTML/CSS/JS with no build step. It shows a prominent mode banner, 5 live canvas panels (one WebSocket, closed while the tab is hidden) with status, source mode, FPS, latency, rx/inferred/dropped counts and a reconnect button, global cards (FPS, latency, Q1/Q2 depths, current/mean batch size plus a histogram, CPU/RAM, GPU/VRAM), and a detection history table filtered by stream, class and time with cursor "load more". It links to the phone page `web/phone/` (Agent S). A disclaimer states that no box is not evidence of healthy plants.

## Running
```bash
# 1) model server (Agent M) — mock for development
uv run python -m src.model_server --backend mock            # exact flags: see Agent M docs
# 2) pipeline + API + dashboard
uv run python scripts/run_a1.py --mode mock --source-mode file --synthetic   # local synthetic clips, no MediaMTX
uv run python scripts/run_a1.py --mode simulated --source-mode rtsp          # MediaMTX loops + real model
uv run python scripts/run_a1.py --api-only                                    # serve stored events only
# open http://127.0.0.1:8001/
# 3) export replay fixture for Assignment 2
uv run python scripts/export_events_fixture.py --since=-2h --out reports/pipeline/events_fixture.jsonl
# tests
uv run pytest -q tests/test_pipeline_*.py tests/test_api_*.py
```
Bind address: `A1_API_HOST`/`A1_API_PORT` (default 127.0.0.1:8001). For LAN use, put the API behind a reverse proxy or firewall rather than binding to 0.0.0.0. Reconnect stays localhost-only either way.

## Limitations
- MJPEG shows only inferred frames (about `infer_fps`), not the full source frame rate.
- Event writes are asynchronous and bounded (`event_write_dropped` is counted if SQLite falls behind).
- Mock and synthetic runs only validate the pipeline. They say nothing about detection accuracy.
