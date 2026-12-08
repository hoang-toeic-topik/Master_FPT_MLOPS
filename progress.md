# AgriVision AI — progress

Last updated: 2026-12-07 23:15 (coordinator). Status values: DONE / PARTIAL / PENDING / BLOCKED. Mock/synthetic/replay evidence is never presented as real-model results.

**User decision 2026-12-07:** Langfuse is NOT required. A2.7–A2.9 evidence = local trace log (`Assignment_2/reports/runtime/traces.jsonl`) + application-side live evaluation scores (`Assignment_2/reports/evaluation/`), documented here instead of Langfuse screenshots.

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
| A1.3 | Data Collection | PENDING | needs Roboflow export (ROBOFLOW_API_KEY in Colab Secrets) |
| A1.4 | Finetune YOLO26 | PENDING | training not run yet |
| A1.5 | Inference System Architecture | PARTIAL | mock 5-stream run `reports/pipeline/mock_smoke_*.json`, dashboard PNG |
| A1.6 | Hardware acceleration | PARTIAL | base-COCO smoke: CPU vs CUDA vs TensorRT FP16 `reports/model/*` |
| A1.7 | Compression / batching | PARTIAL | FP16 + TRT FP16 base-COCO smoke; batching histogram (mock) |
| A1.8 | Performance testing | PARTIAL | mock 1/3/5-stream `reports/benchmarks/pipeline_mock-smoke_*` |
| A2.1–A2.5 | Problem … Tool calling | PARTIAL | replay + deterministic planner; no real LLM configured |
| A2.6 | Sequence diagrams | DONE | `Assignment_2/docs/components/agents.md` |
| A2.7 | Monitoring (Dashboard) | PARTIAL (no Langfuse by decision) | local trace log + eval summary |
| A2.8 | Monitoring (Traces) | PARTIAL (no Langfuse by decision) | `reports/runtime/traces.jsonl` |
| A2.9 | Live evaluations | PARTIAL | 7 evaluators, 12 replay cases `reports/evaluation/replay_summary.json` |
| A2.10 | Limitations | PARTIAL | docs |

## Open blockers
- Training: Colab GPU (user's paid account, local Chrome) + `ROBOFLOW_API_KEY` secret.
- YouTube media (AV1–AV3): download blocked by YouTube (HTTP 403); user to provide MP4s in `Assignment_1/media/`.
- Phone streams: need 2 phones on LAN.
- Real LLM for A2: optional, needs provider key in `Assignment_2/.env`.

## Log
- 17:05 env inspected, contracts v1.0.0, 6 agents launched.
- 17:30–22:40 streaming, model server, pipeline/API/UI, agents, evaluation, QA, TensorRT done; tests green; commits.
- 22:45 demo video + slide deck produced.
- 23:15 switched Chrome control to the local Ubuntu browser (earlier session had been driving a different Windows browser); re-uploading notebook to Colab.
