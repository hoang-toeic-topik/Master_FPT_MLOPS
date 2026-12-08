# AgriVision shared contracts (v1.0.0) — owned by Coordinator

Single source of truth. Assignment_2 keeps a versioned copy in `Assignment_2/contracts/` and a drift test compares SHA256.

## Files
- `detection_event.schema.json` — one event per inferred frame.
- `inference.proto` — batch gRPC between prediction worker and the separate model server.
- `streams.example.yaml` — five stream definitions CAM01..CAM05.
- `model_manifest.schema.json` — manifest produced by Colab training and consumed by model server.

## Ports (localhost by default, override via env)
| Service | Env var | Default |
|---|---|---|
| A1 HTTP API (FastAPI) | `A1_API_PORT` | 8001 |
| Model server gRPC | `MODEL_GRPC_PORT` | 50051 |
| A1 dashboard (served by API at `/` or Vite dev) | `A1_WEB_PORT` | 3001 |
| A2 API | `A2_API_PORT` | 8002 |
| A2 dashboard | `A2_WEB_PORT` | 3002 |
| MediaMTX RTSP | — | 8554 |
| MediaMTX WebRTC/WHIP (HTTPS for phones) | — | 8889 |
| MediaMTX HLS | — | 8888 |
| Langfuse (if self-hosted) | — | 3003 |

## A1 read-only HTTP API (consumed by A2 via `A1_BASE_URL`, default `http://127.0.0.1:8001`)

- `GET /health` → `{"status":"ok","mode":"real|simulated|mock","model_id":..,"model_loaded":bool,"time":iso}`
- `GET /api/v1/streams` → `{"items":[StreamStatus]}` where
  `StreamStatus = {stream_id, name, source_type: "file_loop"|"phone"|"rtsp", source_mode, url_redacted, status: "online"|"offline"|"reconnecting"|"stopped", last_capture_at, last_inference_at, frames_received, frames_inferred, frames_dropped, inferred_fps, location|null}`
- `GET /api/v1/detections?stream_id=&class_name=&since=&until=&min_confidence=&limit=100&cursor=&only_with_detections=false`
  → `{"items":[DetectionEvent], "next_cursor": str|null, "count": int}`; ordered by `captured_at` DESC; `limit` max 1000; `cursor` opaque.
- `GET /api/v1/detections/aggregate?since=&until=&stream_id=&bucket_seconds=60&incident_gap_seconds=10`
  → `{"window":{since,until}, "by_stream":{CAM01:{frames_inferred, frames_with_detections, boxes_total, by_class:{name:{boxes, frames, incidents, mean_conf, max_conf}}}}, "buckets":[{t, stream_id, class_name, boxes}], "definitions":{...}}`
- `GET /api/v1/metrics` → pipeline metrics (queue depths, drops, batch size histogram, fps, latency p50/p95, gpu).
- Errors: HTTP 4xx/5xx with `{"error":{"code":"INVALID_ARGUMENT|NOT_FOUND|PERMISSION_DENIED|UNAVAILABLE|INTERNAL","message":str}}`.
- `count` = number of items in the current page (not total matches). With `class_name`/`min_confidence` filters only matching events are returned and each event's `detections` is trimmed to matching boxes.
- Time filters: ISO-8601 UTC (`2026-12-07T10:00:00Z`) or relative `-30m`, `-2h`.

## Definitions
- **frame detection**: one box in one inferred frame. The same pest seen in 50 frames = 50 boxes.
- **incident**: consecutive frames of the same `(stream_id, class_name)` with gaps ≤ `incident_gap_seconds` merged into one incident. Incidents are NOT verified unique pest counts.
- **Retention**: SQLite, keep last 7 days or 2,000,000 events (configurable `A1_RETENTION_DAYS`, `A1_RETENTION_MAX_EVENTS`).
- **source_mode**: see schema. Mock events must never be presented as real detections.
