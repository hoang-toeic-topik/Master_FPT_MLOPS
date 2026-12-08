# AgriVision AI — Assignment 1: Real-time Multi-stream Rice Pest & Disease Detection

Status: work in progress. See `docs/REQUIREMENTS.md` for the live rubric status and `docs/STATUS.md` for the task ledger.
Nothing in this README is a measured result unless it links an evidence file.

## Overview
A YOLO26n detector, fine-tuned on Colab (transfer learning, first 10 layers frozen) on a small public rice
pest/disease dataset, is served by a **separate gRPC model server** and fed by **five independent video streams**
(three looped YouTube-derived/permitted clips over RTSP, two phone cameras via WebRTC/WHIP — or simulated fallbacks,
clearly labelled). Detections are stored in SQLite and exposed through a read-only HTTP API consumed by Assignment 2.

Users: farm technicians/agronomists monitoring fields. Constraints: small dataset (~313 images, 4 classes), CPU
laptop GPU (4 GB VRAM), close-up imagery (drone/altitude detection is out of scope).

## Architecture (summary)
`AV sources → ingestion threads (receive + resize) → bounded Queue 1 (per-stream, drop stale) → prediction worker
(micro-batch ≤5, timeout) → batch gRPC → model server (separate process) → Queue 2 → renderer/MJPEG → web UI`,
plus `prediction worker → SQLite event store → FastAPI /api/v1/*`. Details: `docs/ARCHITECTURE.md`.
NVIDIA Triton is **not** used (no NVIDIA container runtime; ~15 GB image vs ~22 GB free disk); the separate gRPC
model server is a functional serving alternative, with a migration path documented in `docs/ARCHITECTURE.md`.

## Environments
Actually detected (`make collect-env` → `reports/env/env_devlaptop_*.txt`): Ubuntu 24.04, i7-11800H (8C/16T),
15 GB RAM, **NVIDIA RTX 3050 Laptop 4 GB** (driver 595.99, CUDA 13.2), Python 3.12.3, uv 0.12, Docker 29.3 (no NVIDIA
container runtime), FFmpeg 6.1.1; torch 2.15.0+cu132 (CUDA available), ONNX Runtime 1.32 (TensorRT/CUDA/CPU providers),
Ultralytics 8.4.229. GPU runtimes: PyTorch CUDA FP32/FP16, ORT CUDA, TensorRT EP if usable; CPU baseline on the same host.

## Installation
```bash
cd Assignment_1
make setup            # uv sync, gRPC stubs, config/streams.yaml, .env, MediaMTX binary, synthetic test media
make test             # unit/contract tests; log saved to reports/tests/pytest_<timestamp>.txt
```
No `sudo` is required. Copy `.env.example` → `.env` to override ports/paths.

## Reproducible commands
| Command | Purpose |
|---|---|
| `make demo-mock` | functional demo with the deterministic **MOCK** detector (labelled in UI; not real detections) |
| `make import-model MODEL_DIR=/abs/path/bundle` | import Colab bundle (`best.pt`, `best.onnx`, `manifest.json`); safe to re-run |
| `make demo` | real model; fails clearly if no imported weights |
| `make streams-start [STREAM_ARGS="--synthetic --simulate-phones"]` / `make streams-stop` | MediaMTX + looped FFmpeg RTSP publishers (`scripts/start_streams.sh`, logs in `logs/streaming/`) |
| `make benchmark` | model benchmarks + 1/3/5-stream pipeline benchmarks + charts |
| `make health` / `make logs` / `make stop` | operations |
| `make collect-env` | record actual host specs to `reports/env/` |
| `make streams-health` | per-stream publisher health |

## Ports
| Service | Default | Env var |
|---|---|---|
| A1 HTTP API + dashboard | 8001 | `A1_API_PORT` |
| Model server gRPC | 50051 | `MODEL_GRPC_PORT` |
| A1 dashboard (Vite dev, optional) | 3001 | `A1_WEB_PORT` |
| MediaMTX RTSP / HLS / WebRTC(WHIP) | 8554 / 8888 / 8889 | — |

## Data, media and licences
- Dataset: Roboflow Universe **"rice-disease-and-pest"** by **label-knoos**, https://universe.roboflow.com/label-knoos/rice-disease-and-pest, licence **CC BY 4.0** (attribution required). Version/export counts and access date: recorded in the training manifest (pending). No peer-reviewed paper describing this dataset has been verified.
- Base weights: official Ultralytics `yolo26n.pt` (AGPL-3.0 Ultralytics licence applies to Ultralytics code/weights).
- Videos: third-party clips are **not** committed; source URL, creator, licence/permission and verification status are recorded in the media manifest (Agent S). Synthetic test media are generated locally and labelled SYNTHETIC.
- Software: MediaMTX (MIT), FFmpeg (LGPL/GPL), ONNX Runtime (MIT), FastAPI (MIT), gRPC (Apache-2.0).

## AI assistance disclosure
This project was built with substantial assistance from **Claude Code** (Anthropic) acting as coordinator and
parallel implementation agents; Claude in Chrome was used to drive the Colab notebook. All results must be backed by
evidence files in `reports/`; the author reviewed and is responsible for the submission.

## Limitations
- Small dataset (~313 images, 4 classes); per-class test samples are few → wide uncertainty on metrics.
- Possible leakage between Roboflow augmented variants across splits (checked by `scripts/coco_to_yolo.py`, see report).
- Video titles are not ground truth; YouTube-derived clips are domain-shifted from training images.
- Absence of a box does not mean a healthy plant; frame-level detections are not unique pest counts.
- 4 GB VRAM limits batch/resolution; the 25 inferred FPS (5×5) target is unverified until measured.
- Phone streams require physical phones and trusted HTTPS on the LAN; not validated yet.
