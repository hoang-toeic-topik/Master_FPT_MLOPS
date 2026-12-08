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
# Safety net: stale/legacy pid files (older versions stored a subshell pid) — kill leftovers by path.
MTX="$ROOT/infra/bin/mediamtx"
if pgrep -f "^$MTX" >/dev/null 2>&1; then pkill -TERM -f "^$MTX"; sleep 0.5; pkill -KILL -f "^$MTX" 2>/dev/null; echo "[stop_streams] killed leftover mediamtx"; fi
# Leftover publishers (restart loops + ffmpeg children). Skip this script and its ancestors, whose
# command line may contain the pattern text.
anc=" $$ "; p=$$; while [ "$p" -gt 1 ] 2>/dev/null; do p=$(ps -o ppid= -p "$p" | tr -d ' '); anc+="$p "; done
left=()
for pid in $(pgrep -f -- '-rtsp_transport tcp .*rtsp://127.0.0.1:8554/'); do
  [[ "$anc" == *" $pid "* ]] && continue
  case "$(cat /proc/$pid/comm 2>/dev/null)" in ffmpeg|bash) left+=("$pid");; esac
done
if (( ${#left[@]} )); then kill -TERM "${left[@]}" 2>/dev/null; sleep 0.5; kill -KILL "${left[@]}" 2>/dev/null
  echo "[stop_streams] killed ${#left[@]} leftover publisher process(es)"; fi
exit 0
