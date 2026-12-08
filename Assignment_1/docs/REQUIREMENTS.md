# Assignment 1 — Requirements traceability (live status)

Owner: Agent Q. Last update: 2026-12-07 22:25 (local). Status values: `PASS` (evidence file exists and was checked),
`PARTIAL`, `BLOCKED`, `NOT RUN`. No row is PASS without an existing evidence file. MOCK/synthetic/base-COCO
results are never presented as fine-tuned AgriVision model results.

Target host: this Ubuntu laptop — i7-11800H, 15 GB RAM, RTX 3050 Laptop 4 GB (driver 595.99, CUDA 13.2);
snapshot `reports/env/env_devlaptop_20261207_172617.txt`.

## Individual Assignment #1 — eight report items

| ID | Original report item | Implementation path | Evidence path | Status | Blocker / notes |
|---|---|---|---|---|---|
| A1.1 | Problem Description | `README.md` (Overview), `docs/SLIDE_OUTLINE.md` §A1.1 | `README.md` | PARTIAL | Text written; finalise after real results. |
| A1.2 | Solutions | `docs/ARCHITECTURE.md`, `training/AgriVision_YOLO26_Training.ipynb`, `src/` | `docs/ARCHITECTURE.md`, `docs/components/*.md` | PARTIAL | Architecture implemented and documented; transfer-learning result not yet evidenced. |
| A1.3 | Data Collection | `scripts/coco_to_yolo.py` (COCO→YOLO + integrity checks), notebook | `tests/test_coco_conversion.py` (6 tests, SYNTHETIC COCO fixtures), `reports/tests/pytest_20261207_222322.txt` | PARTIAL | Converter verified on synthetic fixtures only. Real Roboflow export (label-knoos/rice-disease-and-pest, CC BY 4.0) counts, samples, `conversion_report.json`: pending from Colab. No peer-reviewed paper verified. |
| A1.4 | Finetune Yolo26 model | `training/AgriVision_YOLO26_Training.ipynb` (`freeze=10`, `epochs=50`, `imgsz=640`, `seed=42`) | executed notebook + `models/<bundle>/manifest.json` (pending) | NOT RUN | Colab training not yet evidenced locally. `models/current` currently holds the **base COCO yolo26n** (not fine-tuned). |
| A1.5 | Inference System Architecture | `src/streaming/`, `src/pipeline/` (Queue 1/2, workers), `src/model_server/` (separate gRPC process), `src/api/`, `web/` | `reports/pipeline/mock_smoke_20261207_173244.json`, `reports/pipeline/dashboard_mock_20261207_173244.png`, `tests/test_integration_pipeline.py` (5 streams, schema, association, batching, clean shutdown) in `reports/tests/pytest_20261207_222322.txt`, `reports/benchmarks/pipeline_mock-smoke_20261207_221921.json` | PARTIAL | Verified end to end with the **MOCK** detector on **SYNTHETIC** local videos (5 streams online, valid events, restart of CAM03 while others continue). Real model + YouTube-derived RTSP feeds + phones pending. Triton NOT used (no NVIDIA container runtime; ~15 GB image vs 22 GB free disk). |
| A1.6 | Hardware acceleration | `src/model_server/backends.py` (torch CPU/CUDA, ORT CPU/CUDA, TensorRT EP), `scripts/benchmark_model.py` | `reports/model/base_yolo26n_smoke_20261207_172800.json`, `reports/model/base_yolo26n_gpu_smoke_20261207_172831.json`, `reports/figures/base_yolo26n_*` | PARTIAL | CPU vs CUDA measured only as a **smoke test with base COCO weights** (5 iterations × 2 trials, Ultralytics sample images). Final comparison with fine-tuned weights pending (coordinator runs GPU benchmarks). |
| A1.7 | Model compression/Batch processing | `scripts/export_optimize.py` (ONNX/FP16/INT8), batched `PredictBatch`, pipeline micro-batching ≤5 | GPU smoke (torch-cuda-fp16 rows, batch 1 vs 5), batch histogram in `reports/benchmarks/pipeline_mock-smoke_*.json` | PARTIAL | Real batching observed in pipeline (MOCK backend: batch sizes 2–5 with 5 streams). FP16 smoke with base weights only; accuracy delta on held-out images and file sizes pending real model. |
| A1.8 | Performance Testing | `scripts/benchmark_pipeline.py`, `scripts/benchmark_model.py`, `scripts/plot_benchmarks.py` | `reports/benchmarks/pipeline_mock-smoke_20261207_221921.{json,csv}`, `reports/figures/pipeline_mock-smoke_*.png` | PARTIAL | Harness verified (1/3/5 streams + sustained run with restart) with **MOCK** backend, 12–18 s windows only. Real-model runs (≥60 s, preferably 2–5 min) pending. |

## Added project requirements (not instructor rubric)

| ID | Requirement | Implementation path | Evidence path | Status | Blocker / notes |
|---|---|---|---|---|---|
| X1 | ≥5 simultaneous independent streams | `config/streams.yaml`, `src/streaming/`, `src/pipeline/` | `reports/pipeline/mock_smoke_*.json`, integration test log | PARTIAL | 5 independent receivers verified with synthetic media + mock model. |
| X2 | 3 YouTube-derived streams | `media/media_manifest.yaml` (Agent S) | media manifest | NOT RUN | Licence/permission per video unverified; videos not committed. |
| X3 | 2 live phone streams | `web/` phone page, MediaMTX WHIP | — | BLOCKED | Needs physical phones; simulated fallback (`--simulate-phones`) clearly labelled. |
