# Master_FPT_MLOPS

Monorepo for the FPT Master's MLOps course. Each assignment is a self-contained project in its own folder
(own `README.md`, `Makefile`, `pyproject.toml`/`uv.lock`, and `.venv` created by `uv`). New assignments
(`Assignment_3`, `Assignment_4`, ...) are added as sibling folders.

## Assignments

| Folder | Topic | Docs |
|---|---|---|
| [`Assignment_1/`](Assignment_1/README.md) | **AgriVision AI**: real-time multi-stream (up to 5 RTSP streams) YOLO26n rice pest/disease inference, gRPC model server (ONNX / ONNX Runtime TensorRT / PyTorch), dashboard, benchmarks | [README](Assignment_1/README.md), [Makefile](Assignment_1/Makefile) |
| [`Assignment_2/`](Assignment_2/README.md) | ReAct agents (with Langfuse tracing) that read and reason over Assignment 1 detections: 3 use cases, labelled evaluation, replay and live-A1 modes | [README](Assignment_2/README.md), [Makefile](Assignment_2/Makefile) |
| [`slides/`](slides/README.md) | Individual report deck covering A1 + A2 (PPTX + PDF, demo video embedded) | [README](slides/README.md) |

## Quick start

Prerequisites: Linux, Python 3.12, [uv](https://docs.astral.sh/uv/), FFmpeg; NVIDIA GPU + CUDA optional (CPU works).
Run `make help` inside any assignment for the full target list.

### Assignment 1
```bash
cd Assignment_1
make setup        # uv sync, gRPC stubs, config/.env, MediaMTX, synthetic media
make test         # unit/contract tests -> reports/tests/
make demo-mock    # MOCK detector, no weights needed (labelled as mock in the UI)
make demo         # real model server + MediaMTX streams + pipeline (needs the tracked model, see below)
make benchmark    # model + pipeline benchmarks and charts -> reports/
make stop
```

### Assignment 2
```bash
cd Assignment_2
make setup        # uv sync, .env from .env.example (add LLM / Langfuse keys there, never commit .env)
make test
make demo-replay  # no A1 required; uses SYNTHETIC fixtures (labelled REPLAY)
make demo         # live mode: start A1 first (cd ../Assignment_1 && make demo or make demo-mock)
make evaluate     # labelled evaluation cases -> reports/evaluation/
make stop
```

## Repository layout
```
Master_FPT_MLOPS/
├── README.md, .gitignore
├── Assignment_1/      # src/, config/, contracts/ (proto), infra/, scripts/, training/, tests/, web/,
│                      # models/, media/, docs/, reports/ (benchmarks, model, demo, figures, env, tests)
├── Assignment_2/      # src/, contracts/, fixtures/, knowledge/, infra/, scripts/, tests/, web/, docs/, reports/
└── slides/            # AgriVision_AI_Individual_Report.{pptx,pdf}, build_deck.py, assets/
```

## Getting the model

Tracked in git: `Assignment_1/models/agrivision-yolo26n-2026-12-07-v4-run1/` with
`best.pt`, `best.onnx`, `manifest.json`, `data.yaml`. Everything else in that folder (`last.pt`,
`optimized/`, `trt_cache/`, `test_subset/`) is local-only.

- **TensorRT engines are not committed** (`*.engine`, `*.plan`, `trt_cache/` are ignored): they are specific to the
  GPU, driver and TensorRT version. They are rebuilt locally on first run of the model server with
  `MODEL_BACKEND=onnx-trt` (e.g. `make model-server MODEL_BACKEND=onnx-trt MODEL_DEVICE=cuda MODEL_HALF=1`);
  optimized ONNX variants come from `make export-optimize`. See [Assignment_1/models/README.md](Assignment_1/models/README.md).

> **Serve `optimized/model_640.onnx`, not `best.onnx`.** The Colab `best.onnx` was exported with `nms=False`
> (one2one head) and scores mAP50 0.168 on the server-path eval vs 0.609 for `optimized/model_640.onnx`
> (one2many + NMS), see `Assignment_1/reports/model/rice_yolo26n_eval_server_paths.json` and
> `rice_yolo26n_val_precision.json` (torch test-subset mAP50 0.772). `optimized/model_640.onnx` is tracked in git;
> the ONNX backends use it by default.
- A new Colab training bundle can be imported with `make import-model MODEL_DIR=/abs/path/to/bundle`.

## Media archive

The media bundle is committed as four split ZIP parts so GitHub accepts each file below the 100 MB limit:

- `Assignment_1/media_archives/media_bundle.zip.part-01`
- `Assignment_1/media_archives/media_bundle.zip.part-02`
- `Assignment_1/media_archives/media_bundle.zip.part-03`
- `Assignment_1/media_archives/media_bundle.zip.part-04`
- `Assignment_1/media_archives/SHA256SUMS`

The archive contains the three authorized YouTube/source videos and the five synthetic test streams plus the five held-out slideshow streams. After cloning, verify and restore the MP4 files with:

```bash
cd Assignment_1
bash scripts/restore_media_archives.sh
```

The restore script checks SHA-256 checksums, joins and validates the split ZIP archive, then extracts it to `Assignment_1/media/*.mp4`. MP4 files are intentionally ignored after extraction and can be regenerated or restored again with the script.

Details and source URLs are in [`Assignment_1/media/media_manifest.yaml`](Assignment_1/media/media_manifest.yaml). Synthetic streams can also be regenerated with `make media` in `Assignment_1`.

## Slides and demo video

- Deck: [`slides/AgriVision_AI_Individual_Report.pptx`](slides/AgriVision_AI_Individual_Report.pptx) and
  [`.pdf`](slides/AgriVision_AI_Individual_Report.pdf); rebuild instructions in [`slides/README.md`](slides/README.md).
- Demo video: `Assignment_1/reports/demo/*.mp4` (embedded on the last slide), with script and key frames in the same folder.

## Adding a new assignment (`Assignment_N`)

1. Create `Assignment_N/` at the repo root; keep it self-contained (no imports from other assignments; integrate
   via documented APIs/contracts, as A2 does with A1).
2. Include `README.md` (goal, quick start, results), a `Makefile` with at least `help`, `setup`, `test`, `demo`, `stop`,
   and `pyproject.toml` + `uv.lock`; `make setup` creates the assignment's own `.venv` via `uv sync`.
3. Use `docs/` for design notes, `reports/` for generated evidence (benchmarks, test logs, screenshots), and
   `slides/` for its presentation (or extend the root `slides/`).
4. Add an `Assignment_N/.gitignore` for large or local-only artifacts (weights, media, runtime state, `.env`) and add a
   row to the table above.

## Attribution

- **Dataset**: "rice disease and pest" by label-knoos, Roboflow Universe
  (https://universe.roboflow.com/label-knoos/rice-disease-and-pest), version 4, licensed CC BY 4.0 per the project page.
- **Field video AV3**: "Giải pháp quản lý đạo ôn sụp mặt hiệu quả" by NÔNG NGHIỆP HAI LÚA VÀNG, YouTube, CC BY (not redistributed here).
- **AI assistance**: code, documentation and slides were developed with the help of Claude Code (Anthropic) as an AI
  coding assistant; all results were reviewed and run by the author, and measured numbers come from the evidence files in `reports/`.
