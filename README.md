# Master_FPT_MLOPS

Two labs of the FPT Master's MLOps course, built as one system: **AgriVision AI** finds rice pests and diseases
in live video, and an AI agent answers questions about what the cameras saw.

Lab 1 is in the folder `Assignment_1/` and Lab 2 in `Assignment_2/` (the folder names are kept so that existing paths keep working).

| Folder | What it is |
|---|---|
| [`Assignment_1/`](Assignment_1/README.md) | Five RTSP video streams → fine-tuned YOLO26n on a separate gRPC model server → live dashboard and detection API |
| [`Assignment_2/`](Assignment_2/README.md) | ReAct agent (LangGraph, Gemini) that reads the Lab 1 detections; every request is traced and scored in Langfuse |
| [`slides/`](slides/README.md) | Report deck for both labs (PPTX, PDF) with the demo videos |

Diagrams and a short explanation of both flows (Vietnamese): [`so_do_flow.md`](so_do_flow.md).

## Run everything

```bash
./start_all.sh                  # sets up what is missing, then starts A1 + A2 + Langfuse
NO_LANGFUSE=1 ./start_all.sh    # without Langfuse (saves about 1.5 GB RAM)
./stop_all.sh                   # stops everything, keeps the Langfuse traces
./clean_all.sh                  # frees disk space: deletes everything start_all.sh can create again
```

| Service | Address |
|---|---|
| A1 dashboard and API | http://127.0.0.1:8001 |
| A2 agent UI and API | http://127.0.0.1:8002 |
| Langfuse | http://127.0.0.1:3003 |
| Model server (gRPC) | 127.0.0.1:50051 |
| MediaMTX (RTSP) | 127.0.0.1:8554 |

Logs are in `logs/run/`. The Langfuse login is in `Assignment_2/infra/langfuse/.env`, which is created on the first start
and never committed.

## First-time setup

Needs Linux, Python 3.12, [uv](https://docs.astral.sh/uv/), FFmpeg, Docker with Compose (for Langfuse) and an NVIDIA GPU
for `start_all.sh`. The labs also run without a GPU, see their READMEs.

```bash
cp Assignment_2/.env.example Assignment_2/.env   # then set LLM_PROVIDER=gemini and GEMINI_API_KEY=...   (never commit .env)
./start_all.sh
```

The first start creates both Python environments, unpacks the videos, downloads MediaMTX and the Langfuse images and builds the
TensorRT engine for your GPU. It needs the network and about 20 GB of free disk space, and can take a long time on a slow
connection. `SETUP_ONLY=1 ./start_all.sh` prepares the environments and videos without starting anything. Later starts skip the setup.

Without an LLM key, A2 still runs with a rule-based planner and says so in the UI.

## Results

| What | Result | Evidence |
|---|---|---|
| Model on the test set (51 images, 292 boxes) | mAP50 0.772, mAP50-95 0.526 | `Assignment_1/reports/training/metrics_test.json` |
| Live view, 5 cameras | 25 fps video per camera | `Assignment_1/reports/pipeline/live_view_ws_20261213.json` |
| Inference, 5 cameras | 25.3 frames/s in total (target 25), end-to-end latency p50 128 ms, p95 182 ms | same file |

Measured on a laptop with an i7-11800H and an RTX 3050 4 GB. The inputs are simulated streams: three looped videos and two
streams of held-out test images. On real field video the model still makes false detections; see the limitations in the
assignment READMEs.

## Repository layout

```
├── start_all.sh, stop_all.sh      set up and run, or stop, the whole system
├── clean_all.sh                   free disk space
├── so_do_flow.md                  flow diagrams (Vietnamese)
├── how_to_resolve.md              how each requirement was solved (Vietnamese)
├── giai_thich.md                  slide-by-slide speaker notes (Vietnamese)
├── progress.md                    status per requirement
├── Assignment_1/                  src/ scripts/ config/ contracts/ web/ tests/ models/ media/ training/ docs/ reports/
├── Assignment_2/                  src/ scripts/ contracts/ fixtures/ knowledge/ infra/ web/ tests/ docs/ reports/
└── slides/                        deck, build_deck.py, record_demo.py
```

Each lab is self-contained: its own `Makefile` (`make help`), `pyproject.toml` and `.venv`. Lab 2 talks to
Lab 1 only through its HTTP API.

## Model files

`Assignment_1/models/agrivision-yolo26n-2026-12-07-v4-run1/` is the model in use. `models/v3/` is a second candidate with
fewer false detections on field video but a lower test score. TensorRT engines are not committed; they are built on each
machine.

> Serve `optimized/model_640.onnx`, not `best.onnx`. The Colab export `best.onnx` uses the wrong detection head for this
> server and scores mAP50 0.168 there, against 0.609 for `model_640.onnx`
> (`Assignment_1/reports/model/rice_yolo26n_eval_server_paths.json`).

## Media archive

The videos are stored as a ZIP in four parts, because GitHub limits each file to 100 MB:
`Assignment_1/media_archives/media_bundle.zip.part-01` to `part-04`, with checksums in `SHA256SUMS`. It holds the three
source videos, five synthetic streams and five streams of held-out test images.

```bash
cd Assignment_1 && bash scripts/restore_media_archives.sh   # checks SHA-256, then writes media/*.mp4
```

The extracted MP4 files are git-ignored. Sources and licence status are in
[`media_manifest.yaml`](Assignment_1/media/media_manifest.yaml).

## Attribution

- **Dataset:** "rice disease and pest" by label-knoos, [Roboflow Universe](https://universe.roboflow.com/label-knoos/rice-disease-and-pest), version 4, CC BY 4.0. The extra datasets used only for v3 are also CC BY 4.0 and are listed in the deck.
- **Videos:** AgriJapan, Abid Ali Agrarian and NÔNG NGHIỆP HAI LÚA VÀNG on YouTube; links and permissions are in `media_manifest.yaml`.
- **AI assistance:** code, documentation and slides were developed with the help of Claude Code (Anthropic). Measured numbers come from the evidence files in `reports/`.
