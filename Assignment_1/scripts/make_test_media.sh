#!/usr/bin/env bash
# Generate clearly labeled SYNTHETIC test media: media/synthetic_av{1..5}.mp4
# Usage: scripts/make_test_media.sh [seconds=20] [fps=15] [WxH=1280x720]
# Runs at low priority (nice 19, 2 threads) to keep the laptop responsive. Idempotent (skips existing).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DUR="${1:-20}"; FPS="${2:-15}"; SIZE="${3:-1280x720}"
mkdir -p "$ROOT/media"
FONT="$(fc-match -f '%{file}' 'DejaVu Sans:bold' 2>/dev/null || true)"
FONTOPT=""; [[ -n "$FONT" && -f "$FONT" ]] && FONTOPT="fontfile=${FONT}:"
for n in 1 2 3 4 5; do
  out="$ROOT/media/synthetic_av${n}.mp4"
  if [[ -s "$out" && "${FORCE:-0}" != 1 ]]; then echo "[make_test_media] exists: $out"; continue; fi
  hue=$(( n * 60 ))
  nice -n 19 ffmpeg -hide_banner -loglevel error -y -threads 2 \
    -f lavfi -i "testsrc2=size=${SIZE}:rate=${FPS}:duration=${DUR}" \
    -vf "hue=h=${hue},drawbox=x=0:y=0:w=iw:h=90:color=black@0.7:t=fill,drawtext=${FONTOPT}text='SYNTHETIC TEST STREAM AV${n} - NOT REAL FIELD DATA':fontcolor=yellow:fontsize=36:x=(w-tw)/2:y=25,drawtext=${FONTOPT}text='%{pts\:hms}':fontcolor=white:fontsize=28:x=20:y=h-50" \
    -c:v libx264 -preset veryfast -pix_fmt yuv420p -g "$((FPS*2))" -bf 0 -movflags +faststart "$out"
  echo "[make_test_media] wrote $out"
done
