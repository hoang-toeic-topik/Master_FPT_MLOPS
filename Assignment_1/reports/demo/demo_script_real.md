# AgriVision AI — demo video (REAL model)

File: `agrivision_demo_real.mp4` (H.264 1280x720, 25 fps, 90.8 s, 2.8 MB, no audio). Recorded 2026-12-08. The old mock video `agrivision_demo_mock.mp4` is kept.
Key frames: `real_keyframes/*.png`.

**What is real:** detections come from the fine-tuned YOLO26n `agrivision-yolo26n 2026-12-07-v4-run1` (4 classes: blight, rice blast, rice bug, rice-leaf roller),
served by the gRPC model server with ORT TensorRT EP FP16 (`--onnx-path models/current/optimized/model_640.onnx`, one2many head + server NMS) on the RTX 3050 Laptop GPU.
**Inputs (SIMULATED mode):** CAM01–03 = user-provided YouTube MP4s (AV1 rice bug, AV2 leaf roller, AV3 rice blast) looped through MediaMTX RTSP (`-c copy`);
CAM04–05 = simulated phones that publish held-out TEST-image slideshows (`media/heldout_av4/5.mp4`, Roboflow test split, never used for training). No real phones.
**A2:** LIVE mode against this A1 run (`A2_MODE=live`, `A1_BASE_URL=http://127.0.0.1:8001`). The planner is the deterministic test planner, **not an LLM**.

## Segments
| Time | Content |
|---|---|
| 0:00–0:08 | Title card + Part 1 card |
| 0:08–~0:25 | A1 dashboard: SIMULATED banner, model id, 5 live panels with real class names, global metrics |
| ~0:25–0:35 | CAM03 Reconnect clicked (receiver restart); other streams continue |
| ~0:35–0:50 | SQLite detection history, then a filter (CAM01, class "rice bug", last 5 min) |
| ~0:50–1:26 | Part 2 card; A2 LIVE UC1 (most pests: tool calls get_stream_status / aggregate_detections / get_detection_history), UC2 (rice blast CAM03: risk indicator + KB sources), UC3 (report) |
| 1:26–1:31 | Closing card |

## Honest caveats visible in the video
- Domain shift on the YouTube field videos: presenters and wide-field scenes are sometimes boxed as `rice-leaf roller` / `rice bug` with low-medium confidence (false positives). AV3 (blast) gives almost no `rice blast` boxes.
- Held-out slideshow streams are still images repeated; per-frame boxes over-count.
- During recording, headless Chrome screenshotting (~2–4 fps at 1600x900) competed for CPU, so the dashboard shows ~15 inferred FPS and e2e p50 ~530 ms in some frames.
  Without the recorder, the same setup measured 24.4 FPS aggregate (`reports/benchmarks/pipeline_real_trt_fp16_20261208_140914.*`).
- The bottom caption is cut off at the right edge in some A1 frames (long text).

## How it was produced
1. `PHONE1_MEDIA=media/heldout_av4.mp4 PHONE2_MEDIA=media/heldout_av5.mp4 nice -n 19 scripts/start_streams.sh --simulate-phones --copy`
2. `nice -n 19 uv run python -m src.model_server.server --model-dir models/current --onnx-path models/current/optimized/model_640.onnx --backend onnx-trt --device cuda --half`
3. `nice -n 19 uv run python scripts/run_a1.py --mode simulated --source-mode rtsp --simulate-phones --config config/streams.live.yaml --model-target 127.0.0.1:50051 --port 8001`
4. `A2_MODE=live A1_BASE_URL=http://127.0.0.1:8001 uv run python scripts/run_a2.py --mode live --port 8002`
5. Headless Chrome driven over CDP (throw-away `uv run --no-project --with websocket-client --with pillow` scripts), PIL captions, ffmpeg concat (libx264 crf 24).
