#!/usr/bin/env bash
# Start MediaMTX + FFmpeg looped real-time publishers.
# Usage: scripts/start_streams.sh [--lan] [--simulate-phones] [--synthetic] [--fps N] [--size WxH]
#   --synthetic        publish media/synthetic_avN.mp4 instead of the real AV MP4s (labeled synthetic)
#   --simulate-phones  also publish fallback media to phone1/phone2 (labeled simulated)
#   --lan              bind MediaMTX to 0.0.0.0 so phones on the LAN can publish (see infra/README_streaming.md)
#   --copy             no re-encode: stream-copy the source H.264 (ignores --fps/--size; low CPU)
#   --cached           publish the stream-friendly copies in media/stream_cache/ (built once by
#                      scripts/prepare_stream_media.sh: 25 fps, no B-frames, 1 s GOP); implies --copy. Recommended.
#   env PHONE1_MEDIA / PHONE2_MEDIA override the --simulate-phones fallback files
#   --fps/--size       publish frame rate / resolution (default 15 / 1280x720, env STREAM_FPS / STREAM_SIZE;
#                      --fps 0 / --size 0 keep source values).
# PID files + logs: logs/streaming/*.pid|*.log . Stop with scripts/stop_streams.sh.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LOG="$ROOT/logs/streaming"; mkdir -p "$LOG"
LAN="${AGRI_STREAM_LAN:-0}"; SIMPH=0; SYN=0; COPY=0; CACHED=0; FPS="${STREAM_FPS:-15}"; SIZE="${STREAM_SIZE:-1280x720}"
while [[ $# -gt 0 ]]; do case "$1" in
  --lan) LAN=1;; --simulate-phones) SIMPH=1;; --synthetic) SYN=1;; --copy) COPY=1;; --cached) CACHED=1; COPY=1;;
  --fps) FPS="$2"; shift;; --size) SIZE="$2"; shift;;
  *) echo "unknown arg $1" >&2; exit 2;; esac; shift; done

[[ "$CACHED" == 1 && "$SYN" == 0 ]] && "$ROOT/scripts/prepare_stream_media.sh"
MTX="$ROOT/infra/bin/mediamtx"
[[ -x "$MTX" ]] || "$ROOT/scripts/setup_mediamtx.sh"
[[ -s "$ROOT/infra/certs/server.crt" ]] || "$ROOT/scripts/gen_certs.sh"

if [[ -f "$LOG/mediamtx.pid" ]] && kill -0 "$(cat "$LOG/mediamtx.pid")" 2>/dev/null; then
  echo "[start_streams] mediamtx already running (pid $(cat "$LOG/mediamtx.pid"))"
else
  if [[ "$LAN" == 1 ]]; then
    export MTX_RTSPADDRESS=0.0.0.0:8554 MTX_RTPADDRESS=0.0.0.0:8000 MTX_RTCPADDRESS=0.0.0.0:8001 \
           MTX_HLSADDRESS=0.0.0.0:8888 MTX_WEBRTCADDRESS=0.0.0.0:8889 MTX_WEBRTCLOCALUDPADDRESS=0.0.0.0:8189
    echo "[start_streams] LAN MODE: MediaMTX exposed on all interfaces (restrict with ufw to your LAN subnet)"
  fi
  # exec => $! is mediamtx's real pid; setsid => own process group (no fork: not a group leader here)
  (cd "$ROOT/infra" && exec setsid nohup "$MTX" mediamtx.yml) >"$LOG/mediamtx.log" 2>&1 &
  echo $! >"$LOG/mediamtx.pid"
  sleep 1
  kill -0 "$(cat "$LOG/mediamtx.pid")" || { echo "mediamtx failed; see $LOG/mediamtx.log" >&2; exit 1; }
  echo "[start_streams] mediamtx pid $(cat "$LOG/mediamtx.pid")"
fi

publish() {  # name media_file
  local name="$1" file="$2"
  if [[ "$CACHED" == 1 && -s "$ROOT/media/stream_cache/$(basename "$file")" ]]; then
    file="$ROOT/media/stream_cache/$(basename "$file")"; fi
  if [[ ! -s "$file" ]]; then echo "[start_streams] SKIP $name: missing $file (see media/media_manifest.yaml)" >&2; return 0; fi
  if [[ -f "$LOG/pub_$name.pid" ]] && kill -0 "$(cat "$LOG/pub_$name.pid")" 2>/dev/null; then
    echo "[start_streams] $name already publishing"; return 0; fi
  local vf=()
  local filt=""
  [[ -n "$FPS" && "$FPS" != 0 ]] && filt="fps=$FPS"
  [[ -n "$SIZE" && "$SIZE" != 0 ]] && filt="${filt:+$filt,}scale=${SIZE/x/:}"
  [[ -n "$filt" ]] && vf=(-vf "$filt")
  local enc=(-c:v libx264 -preset ultrafast -tune zerolatency -pix_fmt yuv420p -g 30 -bf 0)
  [[ "$COPY" == 1 ]] && { vf=(); enc=(-c:v copy); }
  # restart-on-exit loop (setsid: own process group so stop_streams.sh can kill the whole group)
  setsid bash -c '
    trap "kill 0" TERM INT
    while true; do
      nice -n 10 ffmpeg -hide_banner -loglevel warning -re -stream_loop -1 -i "$0" -an "${@:3}" \
        -f rtsp -rtsp_transport tcp "rtsp://127.0.0.1:8554/$1"
      echo "[$(date -Is)] ffmpeg exited ($?), restarting in 2s"; sleep 2
    done' "$file" "$name" x "${vf[@]}" "${enc[@]}" >"$LOG/pub_$name.log" 2>&1 &
  echo $! >"$LOG/pub_$name.pid"
  echo "[start_streams] publishing $file -> rtsp://127.0.0.1:8554/$name (pid $!)"
}

M="$ROOT/media"
if [[ "$SYN" == 1 ]]; then
  publish av1 "$M/synthetic_av1.mp4"; publish av2 "$M/synthetic_av2.mp4"; publish av3 "$M/synthetic_av3.mp4"
  [[ "$SIMPH" == 1 ]] && { publish phone1 "$M/synthetic_av4.mp4"; publish phone2 "$M/synthetic_av5.mp4"; }
else
  publish av1 "$M/av1_rice_bug.mp4"; publish av2 "$M/av2_leaf_roller.mp4"; publish av3 "$M/av3_rice_disease.mp4"
  [[ "$SIMPH" == 1 ]] && { publish phone1 "${PHONE1_MEDIA:-$M/av1_rice_bug.mp4}"; publish phone2 "${PHONE2_MEDIA:-$M/av2_leaf_roller.mp4}"; }
fi
echo "[start_streams] done. Health: uv run python scripts/stream_health.py"
