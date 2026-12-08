#!/usr/bin/env bash
# MOCK functional demo (owner: Agent Q). Deterministic MOCK detector + 5 SYNTHETIC local file sources.
# Nothing shown is a real model prediction. Starts: mock gRPC model server (CPU) + run_a1 (mock/file/synthetic).
# Stops both cleanly on Ctrl-C / exit. Optional: DEMO_DURATION=<seconds> for a bounded smoke run.
# Env: MODEL_GRPC_PORT (50051), A1_API_PORT (8001).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PORT="${MODEL_GRPC_PORT:-50051}"
API_PORT="${A1_API_PORT:-8001}"
RUN="$ROOT/logs/run"; mkdir -p "$RUN"
MS_LOG="$ROOT/logs/model_server_mock.log"

[ -f config/streams.yaml ] || cp contracts/streams.example.yaml config/streams.yaml
if [ ! -s media/synthetic_av5.mp4 ]; then
  echo "[demo-mock] generating synthetic test media (nice 19)"; bash scripts/make_test_media.sh
fi

port_open() { uv run --no-sync python -c "import socket,sys; s=socket.socket(); s.settimeout(0.5); sys.exit(0 if s.connect_ex(('127.0.0.1',$1))==0 else 1)"; }
if port_open "$PORT"; then echo "[demo-mock] ERROR: port $PORT already in use (make stop?)"; exit 1; fi
if port_open "$API_PORT"; then echo "[demo-mock] ERROR: port $API_PORT already in use (make stop?)"; exit 1; fi

MS_PID=""
cleanup() {
  if [ -n "$MS_PID" ] && kill -0 "$MS_PID" 2>/dev/null; then
    kill -TERM "$MS_PID" 2>/dev/null || true
    for _ in $(seq 1 20); do kill -0 "$MS_PID" 2>/dev/null || break; sleep 0.2; done
    kill -KILL "$MS_PID" 2>/dev/null || true
    echo "[demo-mock] mock model server stopped"
  fi
  rm -f "$RUN/model_server.pid"
}
trap cleanup EXIT INT TERM

echo "[demo-mock] starting MOCK model server on 127.0.0.1:$PORT (log: $MS_LOG)"
uv run --no-sync python -m src.model_server.server --backend mock --device cpu --port "$PORT" >"$MS_LOG" 2>&1 &
MS_PID=$!
echo "$MS_PID" > "$RUN/model_server.pid"
for _ in $(seq 1 60); do port_open "$PORT" && break; kill -0 "$MS_PID" 2>/dev/null || { cat "$MS_LOG"; exit 1; }; sleep 0.5; done
port_open "$PORT" || { echo "[demo-mock] model server did not open port $PORT"; exit 1; }

echo "[demo-mock] dashboard: http://127.0.0.1:$API_PORT/   (MODE: MOCK, sources: SYNTHETIC)"
CMD=(uv run --no-sync python scripts/run_a1.py --mode mock --source-mode file --synthetic --simulate-phones
     --model-target "127.0.0.1:$PORT" --port "$API_PORT")
set +e
if [ -n "${DEMO_DURATION:-}" ]; then
  timeout --signal=INT --kill-after=10 "$DEMO_DURATION" "${CMD[@]}"; rc=$?
  [ "$rc" = 124 ] && rc=0
else
  "${CMD[@]}"; rc=$?
fi
exit "$rc"
