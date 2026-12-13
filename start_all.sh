#!/usr/bin/env bash
# Start A1 (5 streams, real model, TensorRT FP16) + A2 (Gemini) at low CPU priority (desktop apps go first). Logs in logs/run/.
set -e
unset VIRTUAL_ENV
ROOT="$(cd "$(dirname "$0")" && pwd)"; mkdir -p "$ROOT/logs/run"; L="$ROOT/logs/run"
cd "$ROOT/Assignment_1"
PHONE1_MEDIA=media/heldout_av4.mp4 PHONE2_MEDIA=media/heldout_av5.mp4 nice -n 5 scripts/start_streams.sh --simulate-phones --cached > "$L/streams.log" 2>&1
nohup nice -n 5 uv run --no-sync python -m src.model_server.server --model-dir models/current \
  --onnx-path models/current/optimized/model_640.onnx --backend onnx-trt --device cuda --half > "$L/model_server.log" 2>&1 &
for i in $(seq 1 120); do ss -ltn | grep -q ':50051 ' && break; sleep 2; done
nohup nice -n 5 uv run --no-sync python scripts/run_a1.py --mode simulated --source-mode rtsp --simulate-phones \
  --config config/streams.live.yaml --model-target 127.0.0.1:50051 --port 8001 > "$L/a1.log" 2>&1 &
cd "$ROOT/Assignment_2"
# Local Langfuse (about 1.5 GB RAM). Skip it with: NO_LANGFUSE=1 ./start_all.sh
if [ -z "${NO_LANGFUSE:-}" ]; then scripts/langfuse.sh up > "$L/langfuse.log" 2>&1 && LF="   Langfuse: http://127.0.0.1:3003" || LF="   Langfuse: not running, see logs/run/langfuse.log"; fi
nohup nice -n 19 env A2_MODE=live A1_BASE_URL=http://127.0.0.1:8001 uv run --no-sync python scripts/run_a2.py --mode live --port 8002 > "$L/a2.log" 2>&1 &
echo "A1: http://127.0.0.1:8001   A2: http://127.0.0.1:8002   ${LF:-}   (stop: ./stop_all.sh)"
