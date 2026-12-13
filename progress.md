# AgriVision AI — progress

Last updated: 2026-12-13 (see the last section; older sections are kept as a log). Status values: DONE / PARTIAL / PENDING / BLOCKED. Mock/synthetic/replay evidence is never presented as real-model results.

**Superseded 2026-12-13: Langfuse is now self-hosted and in use.** Earlier decision (2026-12-07): Langfuse is NOT required. A2.7–A2.9 evidence = local trace log (`Assignment_2/reports/runtime/traces.jsonl`) + application-side live evaluation scores (`Assignment_2/reports/evaluation/`), documented here instead of Langfuse screenshots.

## Deliverables
| Item | Status | Path |
|---|---|---|
| Assignment 1 repo (git, local) | DONE — 46/46 tests | `Assignment_1/` (commits 734354b, 0eea90e, c7ecf7c) |
| Assignment 2 repo (git, local) | DONE — 29 tests at commit, + new tests passing | `Assignment_2/` (commits b9e981a, 05f1710) |
| Demo video (MOCK + SYNTHETIC, 93 s) | DONE | `Assignment_1/reports/demo/agrivision_demo_mock.mp4` |
| Slide deck (25 slides, video on last slide) | DONE, real-model slides PENDING | `slides/AgriVision_AI_Individual_Report.pptx` (+ .pdf); rebuild: `cd slides && nice -n 19 .venv/bin/python build_deck.py --pdf` |
| Colab training notebook | READY, not executed | `Assignment_1/training/AgriVision_YOLO26_Training.ipynb` |

## Rubric
| ID | Item | Status | Evidence / blocker |
|---|---|---|---|
| A1.1 | Problem Description | PARTIAL | README, slides |
| A1.2 | Solutions | PARTIAL | docs/ARCHITECTURE.md |
| A1.3 | Data Collection | DONE | Roboflow export used for training (model 2026-12-07-v4-run1) |
| A1.4 | Finetune YOLO26 | DONE | test (51 img/292 boxes): P 0.844 R 0.689 F1 0.759 mAP50 0.772 mAP50-95 0.526 `Assignment_1/reports/training/metrics_test.json`; serve `optimized/model_640.onnx` (server-path mAP50 0.609; Colab `best.onnx` nms=False = 0.168) |
| A1.5 | Inference System Architecture | DONE | real-model smoke `reports/pipeline/real_smoke_20261208_140831.json` (onnx-trt FP16, 5 RTSP streams, ~5.04 fps/stream) |
| A1.6 | Hardware acceleration | DONE | rice model b=1 e2e p50: torch-cpu 132.0 ms, onnx-cpu 52.3, torch-cuda 19.4, onnx-cuda 9.9, TRT FP16 7.4 ms (134.6 img/s; b=5 158.1 img/s) `reports/model/rice_yolo26n_20261208_135711.json` |
| A1.7 | Compression / batching | DONE | FP16 accuracy: mAP50 0.7755 vs FP32 0.7720 (`rice_yolo26n_val_precision.json`); dynamic batching mean 4.95 in sustained 5-stream run |
| A1.8 | Performance testing | DONE | real TRT FP16 `reports/benchmarks/pipeline_real_trt_fp16_20261208_140914.csv`: 1/3/5 streams 4.98/14.30/22.47 fps, sustained 5 streams 150 s 24.45 fps, drop 0.21%, e2e p50/p95 303/538 ms, VRAM 594 MB |
| A2.1–A2.5 | Problem … Tool calling | PARTIAL; A2 live run in progress (Agent R) | replay + deterministic planner; no real LLM configured |
| A2.6 | Sequence diagrams | DONE | `Assignment_2/docs/components/agents.md` |
| A2.7 | Monitoring (Dashboard) | DONE | self-hosted Langfuse v4, `Assignment_2/reports/langfuse/langfuse_dashboard.png` |
| A2.8 | Monitoring (Traces) | DONE | `Assignment_2/reports/langfuse/langfuse_trace.png`, `reports/runtime/traces.jsonl` |
| A2.9 | Live evaluations | DONE (small sample) | 7 evaluators, 12 replay cases, 3 live cases; scores on Langfuse traces `Assignment_2/reports/langfuse/langfuse_scores.png` |
| A2.10 | Limitations | PARTIAL | docs |

## Open blockers
- Demo video with real model + A2 live: in progress (Agent R).
- YouTube media (AV1–AV3): download blocked by YouTube (HTTP 403); user to provide MP4s in `Assignment_1/media/`.
- Phone streams: need 2 phones on LAN.
- Real LLM for A2: optional, needs provider key in `Assignment_2/.env`.

## Log
- 17:05 env inspected, contracts v1.0.0, 6 agents launched.
- 17:30–22:40 streaming, model server, pipeline/API/UI, agents, evaluation, QA, TensorRT done; tests green; commits.
- 22:45 demo video + slide deck produced.
- 23:15 switched Chrome control to the local Ubuntu browser (earlier session had been driving a different Windows browser); re-uploading notebook to Colab.
- 2026-12-08 14:10 rice model results recorded (test mAP50 0.772); ONNX default switched to optimized/model_640.onnx (best.onnx nms=False one2one = mAP50 0.168 server path); model_640.onnx un-ignored. Demo video / A2 live in progress (Agent R).

## Update 2026-12-08 (evening)
- A1 v3 (YOLO26s, +public CC BY 4.0 Roboflow data verified on Universe pages, +126 hard negatives): test mAP50 0.747 / mAP50-95 0.497 (v1: 0.772 / 0.526); field FP on 160 held-out frames 4 vs v1 25. `models/current` stays v1; v3 in `models/v3`. Details: Assignment_1/reports/training/v3/RESULTS.md.
- v2 abandoned (Colab runtime lost at epoch 109; one GPU session per account).
- A2 real LLM: Google Gemini (gemini-3.8-flash) provider added; live eval L01–L03 task_success 1.0 (Gemini 8–17 s, deterministic <0.3 s). Use cases: reports/use_cases/live_gemini_latest.json.
- A2 demo video with Gemini: Assignment_2/reports/demo/agrivision_demo_a2_gemini.mp4 (68.6 s). A1 demo video unchanged.
- Scripts fixed: stop_streams.sh kills MediaMTX; model server defaults to optimized/model_640.onnx.
- Slides: 31 slides, A2.3 now real-LLM evidence, attribution slide, two demo videos at the end. Remaining "pending": Langfuse screenshots (Langfuse not used by team decision).

## Update 2026-12-13
- A1 live view: video now plays at 25 fps, separate from inference (5 fps per camera), over one WebSocket (`src/pipeline/display.py`). 60 s run: 24.8–25 fps per camera, 25.25 inferred fps, e2e p50/p95 128/182 ms (`Assignment_1/reports/pipeline/live_view_ws_20261213.json`). Before the change the dashboard showed about 5 fps.
- JPEG encoding, decoding and preprocessing run in parallel; model input is bit-identical, so accuracy is unchanged.
- A1 and A2 have a new UI (Pico CSS, vendored).
- A2: self-hosted Langfuse v4 (`Assignment_2/scripts/langfuse.sh`, 127.0.0.1:3003) receives traces, token counts and `eval.*` scores.
- A2 fixes: the five-camera report was cut off by the LLM token limit and a truncated tool result; the number check now treats 0.301 and 0.3010 as equal.
- Tests: A1 50 passed, A2 46 passed.
- Both demo videos re-recorded with the new UI (`slides/record_demo.py`). Deck: 32 slides. Flow diagrams: `so_do_flow.md`.
