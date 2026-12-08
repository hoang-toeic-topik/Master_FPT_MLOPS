#!/usr/bin/env bash
# REAL-MODEL demo (owner: Agent Q). Requires an imported bundle (make import-model MODEL_DIR=...).
# Starts: gRPC model server (real backend) + MediaMTX/FFmpeg publishers + run_a1 (simulated|real, rtsp).
# Env: MODEL_BACKEND (torch|onnx|onnx-trt; default torch), MODEL_DEVICE (cuda|cpu), MODEL_HALF=1 (FP16),
#      A1_DEMO_MODE (simulated|real; default simulated), STREAM_ARGS (e.g. "--simulate-phones"),
#      DEMO_DURATION=<s> for a bounded run. Fails clearly (no mock fallback) if weights are missing.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PORT="${MODEL_GRPC_PORT:-50051}"
RUN="$ROOT/logs/run"; mkdir -p "$RUN"
MS_LOG="$ROOT/logs/model_server.log"
MODEL_DIR="${MODEL_DIR:-models/current}"
if [ ! -f "$MODEL_DIR/manifest.json" ]; then
  echo "[demo] ERROR: no imported model at $MODEL_DIR (run: make import-model MODEL_DIR=/abs/path/bundle). Use make demo-mock for the MOCK demo."
  exit 2
fi
[ -f config/streams.yaml ] || cp contracts/streams.example.yaml config/streams.yaml

MS_PID=""
cleanup() {
  if [ -n "$MS_PID" ] && kill -0 "$MS_PID" 2>/dev/null; then
    kill -TERM "$MS_PID" 2>/dev/null || true
    for _ in $(seq 1 20); do kill -0 "$MS_PID" 2>/dev/null || break; sleep 0.2; done
    kill -KILL "$MS_PID" 2>/dev/null || true
  fi
  rm -f "$RUN/model_server.pid"
  bash scripts/stop_streams.sh >/dev/null 2>&1 || true
  echo "[demo] stopped model server and streams"
}
trap cleanup EXIT INT TERM

# ONNX backends: explicit optimized model (fallback: default ONNX in MODEL_DIR, handled by start_model_server.sh)
OPT_ONNX="$MODEL_DIR/optimized/model_640.onnx"
if [ -z "${MODEL_ONNX_PATH:-}" ] && [ -f "$OPT_ONNX" ]; then export MODEL_ONNX_PATH="$OPT_ONNX"; fi
MODEL_BACKEND="${MODEL_BACKEND:-torch}" MODEL_DIR="$MODEL_DIR" bash scripts/start_model_server.sh >"$MS_LOG" 2>&1 &
MS_PID=$!
echo "$MS_PID" > "$RUN/model_server.pid"
for _ in $(seq 1 120); do
  uv run --no-sync python -c "import socket,sys; s=socket.socket(); sys.exit(0 if s.connect_ex(('127.0.0.1',$PORT))==0 else 1)" && break
  kill -0 "$MS_PID" 2>/dev/null || { echo "[demo] model server exited:"; tail -20 "$MS_LOG"; exit 1; }
  sleep 0.5
done
# shellcheck disable=SC2086
bash scripts/start_streams.sh ${STREAM_ARGS:-}
CMD=(uv run --no-sync python scripts/run_a1.py --mode "${A1_DEMO_MODE:-simulated}" --source-mode rtsp
     --model-target "127.0.0.1:$PORT")
[[ " ${STREAM_ARGS:-} " == *" --simulate-phones "* ]] && CMD+=(--simulate-phones)
set +e
if [ -n "${DEMO_DURATION:-}" ]; then
  timeout --signal=INT --kill-after=10 "$DEMO_DURATION" "${CMD[@]}"; rc=$?; [ "$rc" = 124 ] && rc=0
else
  "${CMD[@]}"; rc=$?
fi
exit "$rc"
