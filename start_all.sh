#!/usr/bin/env bash
# One command for everything: ./start_all.sh
# First run (or after ./clean_all.sh): creates the Python environments, unpacks the videos, downloads MediaMTX, builds the
# TensorRT engine. Later runs skip all that. Then starts A1 (5 streams, real model), A2 and Langfuse at low CPU priority.
#   NO_LANGFUSE=1 ./start_all.sh   without Langfuse (saves about 1.5 GB RAM)
#   SETUP_ONLY=1 ./start_all.sh    prepare only, start nothing
# Logs: logs/run/. Stop: ./stop_all.sh. Free disk space: ./clean_all.sh
set -euo pipefail
unset VIRTUAL_ENV
ROOT="$(cd "$(dirname "$0")" && pwd)"; L="$ROOT/logs/run"; mkdir -p "$L"
A1="$ROOT/Assignment_1"; A2="$ROOT/Assignment_2"; MODEL=agrivision-yolo26n-2026-12-07-v4-run1
say() { echo "[$(date +%H:%M:%S)] $*"; }
die() { echo "ERROR: $*" >&2; exit 1; }
listening() { ss -ltn | grep -q ":$1 "; }

# ---- checks
for c in uv ffmpeg curl python3 openssl ss; do command -v "$c" >/dev/null || die "'$c' is not installed (see README.md, First-time setup)"; done
nvidia-smi >/dev/null 2>&1 || die "no NVIDIA GPU found. Without a GPU, see Assignment_1/README.md"
for p in 8001 8002 50051 8554; do ! listening "$p" || die "port $p is in use. If the system is already running, open http://127.0.0.1:8001, or run ./stop_all.sh first"; done

# ---- setup: each step is skipped when its result is already there
venv() {  # folder
  if [ ! -e "$1/.venv/.ready" ] || [ "$1/uv.lock" -nt "$1/.venv/.ready" ]; then
    say "Setup: Python environment of $(basename "$1")$([ "$1" = "$A2" ] || echo " (several GB to download the first time)")"
    (cd "$1" && nice -n 10 uv sync --frozen) || die "uv sync failed in $1. Check the network and the free disk space, then run this script again"
    touch "$1/.venv/.ready"
  fi
}
venv "$A1"; venv "$A2"
mkdir -p "$A1/data" "$A2/reports/runtime"
[ -e "$A1/models/current/manifest.json" ] || ln -sfn "$MODEL" "$A1/models/current"
for v in av1_rice_bug av2_leaf_roller av3_rice_disease heldout_av4 heldout_av5; do
  if [ ! -s "$A1/media/stream_cache/$v.mp4" ]; then
    say "Setup: unpacking and converting the videos (about 1-2 minutes)"
    "$A1/scripts/restore_media_archives.sh" > "$L/setup_media.log" 2>&1 || die "see logs/run/setup_media.log"
    "$A1/scripts/prepare_stream_media.sh" >> "$L/setup_media.log" 2>&1 || die "see logs/run/setup_media.log"
    break
  fi
done
[ -f "$A2/.env" ] || cp "$A2/.env.example" "$A2/.env"
grep -qE '^GEMINI_API_KEY=[^ #]+' "$A2/.env" || say "Note: no GEMINI_API_KEY in Assignment_2/.env, so A2 answers with the rule-based planner, not an LLM"
[ -z "${SETUP_ONLY:-}" ] || { say "Setup done"; exit 0; }

# ---- start
say "Starting 5 RTSP streams"
cd "$A1"
PHONE1_MEDIA=media/heldout_av4.mp4 PHONE2_MEDIA=media/heldout_av5.mp4 nice -n 5 scripts/start_streams.sh --simulate-phones --cached > "$L/streams.log" 2>&1 \
  || die "streams did not start, see logs/run/streams.log"
say "Starting the model server (the first start builds the TensorRT engine, this takes a few minutes)"
nohup nice -n 5 uv run --no-sync python -m src.model_server.server --model-dir models/current \
  --onnx-path models/current/optimized/model_640.onnx --backend onnx-trt --device cuda --half > "$L/model_server.log" 2>&1 &
MS=$!
for _ in $(seq 1 450); do listening 50051 && break; kill -0 $MS 2>/dev/null || die "model server stopped, see logs/run/model_server.log"; sleep 2; done
listening 50051 || die "model server not ready after 15 minutes, see logs/run/model_server.log"
nohup nice -n 5 uv run --no-sync python scripts/run_a1.py --mode simulated --source-mode rtsp --simulate-phones \
  --config config/streams.live.yaml --model-target 127.0.0.1:50051 --port 8001 > "$L/a1.log" 2>&1 &
cd "$A2"
LF=""
if [ -z "${NO_LANGFUSE:-}" ]; then
  say "Starting Langfuse (the first start downloads its Docker images)"
  if scripts/langfuse.sh up > "$L/langfuse.log" 2>&1; then LF="http://127.0.0.1:3003"; else LF="not running, see logs/run/langfuse.log"; fi
fi
nohup nice -n 19 env A2_MODE=live A1_BASE_URL=http://127.0.0.1:8001 uv run --no-sync python scripts/run_a2.py --mode live --port 8002 > "$L/a2.log" 2>&1 &

# ---- wait until it really works
online() { curl -s -m 3 http://127.0.0.1:8001/api/v1/streams | python3 -c "import json,sys; print(sum(s['status']=='online' for s in json.load(sys.stdin)['items']))" 2>/dev/null || echo 0; }
for _ in $(seq 1 60); do N=$(online); [ "$N" = 5 ] && curl -sf -m 3 -o /dev/null http://127.0.0.1:8002/ && break; sleep 2; done
curl -sf -m 3 -o /dev/null http://127.0.0.1:8002/ || die "A2 did not start, see logs/run/a2.log"
[ "$N" = 5 ] || say "WARNING: only $N of 5 cameras are online, see logs/run/a1.log"
say "Ready. Cameras online: $N/5"
echo "  Assignment 1:  http://127.0.0.1:8001"
echo "  Assignment 2:  http://127.0.0.1:8002"
[ -z "$LF" ] || echo "  Langfuse:      $LF"
echo "  Stop: ./stop_all.sh"
