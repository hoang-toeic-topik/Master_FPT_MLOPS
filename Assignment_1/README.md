# Assignment 1 — AgriVision AI: rice pest and disease detection on five live streams

A YOLO26n detector, fine-tuned on a small public rice dataset (4 classes: blight, rice blast, rice bug, rice-leaf roller),
watches five video streams at the same time. A web dashboard shows the live video with boxes, and an HTTP API serves the
detection history to Assignment 2.

## How it works

```
5 RTSP streams (MediaMTX) → one receiver thread per stream ─┬─ 5 frames/s → Queue 1 → micro-batch (up to 5) → gRPC model server
                                                            │                                                       │
                                                            └─ every frame → display (25 fps) ← Queue 2 ←── detections ──→ SQLite → HTTP API
                                                                               │
                                                                               └→ WebSocket → dashboard
```

- **Streams are independent.** Each has its own small buffer; old frames are dropped, so a slow stream never blocks the others.
- **The model server is a separate process.** One gRPC call is one batched forward pass (ONNX Runtime with TensorRT FP16).
- **The video is smooth although the model sees 5 frames per second per camera.** The display plays every frame and draws the
  closest result on it. Between two results the boxes are held, not tracked.

Diagrams: [`../so_do_flow.md`](../so_do_flow.md), [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). Details of the pipeline, API and
live view: [`docs/components/pipeline_api_ui.md`](docs/components/pipeline_api_ui.md).

## Run

The easiest way is [`./start_all.sh`](../README.md#run-everything) in the repository root, after the first-time setup described
there. The dashboard is at http://127.0.0.1:8001.

To run this assignment alone:

| Command | What it does |
|---|---|
| `make setup` | Python env, gRPC stubs, config, MediaMTX, synthetic test media |
| `bash scripts/restore_media_archives.sh` | unpack the videos |
| `bash scripts/prepare_stream_media.sh` | one time: 25 fps copies with regular keyframes; without them the video stutters |
| `make demo-mock` | demo with a fake detector, no GPU or weights needed (labelled MOCK in the UI) |
| `make demo` | demo with the real model; stops with an error if there are no weights |
| `make test` | tests, log saved in `reports/tests/` |
| `make benchmark` | model and pipeline benchmarks with charts |
| `make health`, `make logs`, `make stop` | check, read logs, stop |
| `make import-model MODEL_DIR=/abs/path` | install a new training bundle from Colab |

`make help` lists everything. To measure how smooth the live view is while the system runs:

```bash
uv run --no-sync python scripts/measure_smoothness.py --seconds 60 --transport ws
```

## Ports and settings

| Service | Port | Variable |
|---|---|---|
| Dashboard and HTTP API | 8001 | `A1_API_PORT` |
| Model server (gRPC) | 50051 | `MODEL_GRPC_PORT` |
| MediaMTX RTSP / HLS / WebRTC | 8554 / 8888 / 8889 | – |

Live view: `A1_DISPLAY_FPS` (25; 0 shows only the frames the model saw), `A1_DISPLAY_WIDTH` (640), `A1_DISPLAY_DELAY_S` (0.45).

## Results

Laptop: i7-11800H, 15 GB RAM, RTX 3050 4 GB.

| What | Result | Evidence |
|---|---|---|
| Test set (51 images, 292 boxes) | precision 0.844, recall 0.689, mAP50 0.772, mAP50-95 0.526 | `reports/training/metrics_test.json` |
| TensorRT FP16 against PyTorch on CPU, one image | 3.8 ms against 125 ms | `reports/model/rice_yolo26n_20261208_135711.json` |
| Accuracy with FP16 | mAP50 0.776 against 0.772 with FP32 | `reports/model/rice_yolo26n_val_precision.json` |
| Live view, 5 cameras, 60 s | 24.8–25.0 fps per camera, 95% of frame gaps below 45 ms | `reports/pipeline/live_view_ws_20261213.json` |
| Inference in the same run | 25.3 frames/s in total, end-to-end latency p50 128 ms, p95 182 ms, CPU 49% on average | same file |

An older pipeline benchmark with 1, 3 and 5 streams and a camera restart is in `reports/benchmarks/`.

Demo video: `reports/demo/agrivision_demo_real.mp4` (recorded with [`../slides/record_demo.py`](../slides/README.md)).

## Limitations

- **Small dataset:** about 313 images, and only 51 in the test set, so the scores are uncertain. Blight and rice blast are the weakest classes.
- **Field video is harder than the test set:** the model sometimes boxes people or wide scenes. A second model, `models/v3`, makes
  fewer of these mistakes (4 against 25 on 160 frames without pests) but scores lower on the test set (mAP50 0.747), so the first model stays in use.
- **No box does not mean a healthy plant,** and the same insect is counted again in every frame.
- **Simulated inputs:** CAM01–03 are looped videos, CAM04–05 play held-out test images. Real phone cameras have not been tested.
- **NVIDIA Triton is not used:** the laptop has no NVIDIA container runtime. A migration path is in `docs/ARCHITECTURE.md`.

## Data, licences and AI assistance

- Dataset: ["rice-disease-and-pest"](https://universe.roboflow.com/label-knoos/rice-disease-and-pest) by label-knoos, Roboflow Universe, CC BY 4.0.
- Base weights: Ultralytics `yolo26n.pt` (AGPL-3.0).
- Videos: source, creator and permission for each clip are in [`media/media_manifest.yaml`](media/media_manifest.yaml).
- Software: MediaMTX (MIT), FFmpeg (LGPL/GPL), ONNX Runtime (MIT), FastAPI (MIT), gRPC (Apache-2.0); web assets in [`web/THIRD_PARTY.md`](web/THIRD_PARTY.md).
- Built with substantial help from Claude Code (Anthropic). The author reviewed the work and is responsible for it.
