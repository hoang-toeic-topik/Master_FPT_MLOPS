#!/usr/bin/env bash
# Stop all publishers and MediaMTX started by scripts/start_streams.sh (uses PID files).
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LOG="$ROOT/logs/streaming"
shopt -s nullglob
for f in "$LOG"/pub_*.pid "$LOG"/mediamtx.pid; do
  pid="$(cat "$f")"
  if kill -0 "$pid" 2>/dev/null; then
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null
    for _ in 1 2 3 4 5 6 7 8 9 10; do kill -0 "$pid" 2>/dev/null || break; sleep 0.3; done
    kill -0 "$pid" 2>/dev/null && { kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid"; }
    echo "[stop_streams] stopped $(basename "$f" .pid) (pid $pid)"
  fi
  rm -f "$f"
done
