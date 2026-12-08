# A2 demo video — real Gemini LLM on live A1 detections

File: `agrivision_demo_a2_gemini.mp4` (68.6 s, 1280x800, recorded 2026-12-08).

Setup (all real, nothing mocked):
1. A1: `start_streams.sh --simulate-phones --copy` (MediaMTX + 5 RTSP streams), gRPC model server
   `--backend onnx-trt --device cuda --half --onnx-path models/current/optimized/model_640.onnx`,
   `run_a1.py --mode simulated --source-mode rtsp --simulate-phones --config config/streams.live.yaml` (API :8001).
2. A2: `LLM_PROVIDER=gemini LLM_MODEL=gemini-3.8-flash A2_MODE=live uv run python scripts/run_a2.py --mode live --port 8002`.
3. Headless Chrome (CDP) clicks the UC1/UC2/UC3 buttons in the A2 UI; screenshots captioned with PIL, concatenated with ffmpeg.

Timeline: title card (4 s) -> UC1 "most pests in last 30 min" (wall time 13 s) -> UC2 "rice blast on CAM03" (15 s)
-> UC3 "report for all five cameras" (27 s). For each: answer, sources, tool-call table (agent/tool/args/latency), decision steps.
Waiting time is sped up (one 0.5 s frame per ~1.5 s of real time); answer/tool frames are held 6 s.

Keyframes: `a2_gemini_00_title.png`, `a2_gemini_uc{1,2,3}_answer.png`, `a2_gemini_uc{1,2,3}_tools.png`.
