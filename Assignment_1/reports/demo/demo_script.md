# AgriVision AI — demo video (MOCK + SYNTHETIC)

File: `agrivision_demo_mock.mp4`. H.264, 1280x720, 25 fps, 93.1 s, 3.3 MB, no audio.
Recorded 2026-12-07 on the development laptop.

**Honesty note:** every detection in this video comes from the **MOCK** detector (deterministic fake boxes, class names
`mock_class_N`) running on **SYNTHETIC** test clips (`media/synthetic_av*.mp4`). The A2 part runs in **REPLAY** mode on
synthetic event fixtures and uses the **deterministic test planner, not an LLM**. Real YOLO26 results are still pending
(the model is training on Colab). No numbers were added afterwards: every value in the video is the running system's own UI output.

## Segments
| Time | Segment | What is on screen |
|---|---|---|
| 0:00–0:04 | Title card | "AgriVision AI — functional demo · MOCK detector + SYNTHETIC streams · real model results pending" |
| 0:04–0:06.5 | Part 1 card | A1 pipeline summary; "Boxes shown are NOT model predictions" |
| 0:06.5–0:19 | A1 dashboard | Orange `MODE: MOCK (mock model) · mock-detector` banner. Also global cards (FPS, latency p50/p95, Q1/Q2, batch size histogram, CPU/RAM, GPU/VRAM) and 5 live MJPEG panels (CAM01–CAM05), each marked "SYNTHETIC TEST STREAM … NOT REAL FIELD DATA" |
| 0:19–0:31 | A1 resilience | The CAM03 **Reconnect** button is clicked, which sends `POST /api/v1/streams/CAM03/reconnect`. The button changes to "requested". CAM03's `rx` counter restarts (shown as e.g. `rx 8`) and the clip clock restarts, while CAM01/02/04/05 keep counting |
| 0:31–0:37 | A1 detection history | SQLite-backed history table: all streams, last 30 min, only frames with (MOCK) boxes, mode column = MOCK |
| 0:37–0:46 | A1 history filter | Filter applied: stream CAM03, last 5 min |
| 0:46–0:50 | A1 back to top | Live panels and MOCK banner again |
| 0:50–0:52 | Part 2 card | A2: "Mode REPLAY (SYNTHETIC fixtures) · planner DETERMINISTIC TEST (no LLM)" |
| 0:52–0:55 | A2 UI | Banner: `AgriVision A2 — REPLAY (SYNTHETIC fixtures) | Planner: DETERMINISTIC TEST (no LLM)` |
| 0:55–1:06 | UC1 | Question typed and Ask clicked: "Which camera detected the most rice pests in the last 30 minutes? …". The screen shows the answer, trace id, the `deterministic-test: rule-based-planner (NOT an LLM)` pill, and the tool calls `get_stream_status`, `aggregate_detections`, `get_detection_history` |
| 1:06–1:17 | UC2 | "What might rice blast detections on CAM03 mean, and what should I inspect next?" The screen shows the risk indicator with caveats, IRRI Rice Knowledge Bank sources, and the `search_pest_knowledge` tool call |
| 1:17–1:29 | UC3 | "Generate a monitoring report for all five cameras …" The screen shows the `generate_report` tool call, the decision steps and the structured JSON report |
| 1:29–1:33 | Closing card | Pending items: real YOLO26 model (real detections and benchmarks), real YouTube/phone streams, Langfuse cloud traces, LLM planner run |

A caption bar at the bottom of every screen-capture frame says which mode is shown (MOCK/SYNTHETIC for A1, REPLAY/deterministic test for A2).

## Key frames (PNG, 1280x720)
`01_title.png`, `02_a1_dashboard_5_panels.png`, `03_a1_cam03_reconnect.png`, `04_a1_detection_history.png`,
`05_a2_uc1_answer.png`, `06_a2_uc2_answer_sources.png`, `07_a2_uc3_report.png`, `08_closing.png`.

## How it was produced
1. `CUDA_VISIBLE_DEVICES= nice -n 19 uv run python -m src.model_server.server --model-dir models/current --backend mock --device cpu --port 50051 --host 127.0.0.1` (wait for `READY`).
2. `nice -n 19 uv run python scripts/run_a1.py --mode mock --source-mode file --synthetic --simulate-phones --model-target 127.0.0.1:50051 --port 8001`.
3. Headless Chrome (`--headless=new --remote-debugging-port`) driven through the Chrome DevTools Protocol (`websocket-client` in a throw-away `uv run --with` environment, not added to the repos). It captured `Page.captureScreenshot` at about 5 fps (1600x900), clicked the CAM03 Reconnect button and applied the history filter.
4. A1 was stopped, then A2 was started with `uv run python scripts/run_a2.py --mode replay --host 127.0.0.1 --port 8002`. The 3 use-case questions were typed into the UI over CDP (`Input.insertText`), Ask was clicked, and the result was screenshotted and scrolled to the tool-call table.
5. Frames were captioned with PIL (DejaVu Sans), held for their real capture interval, and encoded with ffmpeg (`libx264 -crf 24 -pix_fmt yuv420p -r 25`).
6. All processes were stopped afterwards (ports 8001/8002/50051 free).

## Known caveats visible in the video
- MJPEG panels refresh at the inferred rate (~5 fps), so the motion is choppy by design.
- The CAM03 reconnect of a local file source is almost instant, so the panel never shows a `reconnecting` state. The evidence of the reconnect is the reset `rx` counter and clip clock.
- When the page is scrolled to the history table, the dashboard's own MOCK banner scrolls off-screen. The caption bar keeps "MOCK detector … SYNTHETIC" visible, and the table's mode column shows MOCK.
- The GPU/VRAM card reports the host GPU through NVML. The mock model server itself ran on CPU.
