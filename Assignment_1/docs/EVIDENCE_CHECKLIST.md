# Assignment 1 — Evidence checklist

Tick only when the file exists and was inspected. Label column: REAL (fine-tuned model, real media), BASE (official
COCO yolo26n, not fine-tuned), MOCK (deterministic fake detector), SYNTHETIC (generated media/fixtures).

| Rubric | Evidence | Path | Label | Present |
|---|---|---|---|---|
| env | Host snapshot | `reports/env/env_devlaptop_*.txt` | REAL host | [x] |
| A1.3 | Converter unit tests | `tests/test_coco_conversion.py`, `reports/tests/pytest_*.txt` | SYNTHETIC | [x] |
| A1.3 | Dataset manifest + `conversion_report.json` + class distribution plot + ≥12 annotated samples | `training/` outputs | REAL | [ ] |
| A1.4 | Executed notebook with outputs | `training/AgriVision_YOLO26_Training.ipynb` (executed copy) | REAL | [ ] |
| A1.4 | Frozen vs trainable params, curves, confusion matrix, test metrics, per-class AP | `training/outputs/` / Drive | REAL | [ ] |
| A1.4 | Model bundle + manifest + SHA256 | `models/<bundle>/manifest.json` | REAL | [ ] |
| A1.5 | Pipeline smoke (API, streams, metrics, reconnect) | `reports/pipeline/mock_smoke_*.json` | MOCK + SYNTHETIC | [x] |
| A1.5 | Dashboard screenshot | `reports/pipeline/dashboard_mock_*.png` | MOCK + SYNTHETIC | [x] |
| A1.5 | Dashboard screenshot with real model | `reports/pipeline/dashboard_real_*.png` | REAL | [ ] |
| A1.5 | Integration test log (5 streams, schema, association, shutdown) | `reports/tests/pytest_*.txt` | MOCK | [x] |
| A1.6 | CPU vs CUDA smoke | `reports/model/base_yolo26n_*smoke*.json` | BASE | [x] |
| A1.6 | CPU vs CUDA with fine-tuned weights (≥30 iters × 3 trials) | `reports/model/*.json` | REAL | [ ] |
| A1.7 | FP16 / ONNX / TensorRT + accuracy delta on held-out images + file sizes | `reports/model/*.json`, `models/current/optimized/` | REAL | [ ] |
| A1.7 | Observed micro-batch distribution | `reports/benchmarks/pipeline_*.json` | MOCK (so far) | [x] |
| A1.8 | 1/3/5 streams + sustained run with restart, raw + charts | `reports/benchmarks/pipeline_*.json|csv`, `reports/figures/pipeline_*.png` | MOCK (so far) | [x] |
| A1.8 | Same with real model, ≥60 s | `reports/benchmarks/pipeline_<real>_*.json` | REAL | [ ] |
| X2 | Media manifest with licence/permission per video | `media/media_manifest.yaml` | REAL | [ ] verify |
| X3 | Phone streams screenshot | `reports/streaming/` | REAL | [ ] (BLOCKED: no phones) |
