#!/usr/bin/env bash
# One-time conversion of the stream sources to a stream-friendly H.264: 25 fps, 1280x720, NO B-frames,
# 1 s keyframe interval, no scene-cut keyframes. Output: media/stream_cache/ (gitignored, rebuilt when the source is newer).
# Why: publishing the originals with -c copy gave B-frames (wrong order with low_delay decoding), up to ~10 s
# between keyframes (slow join, read timeouts) and 60 fps on AV1 (wasted decode CPU).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; OUT="$ROOT/media/stream_cache"; mkdir -p "$OUT"
FPS="${STREAM_FPS:-25}"
files=("$@"); [[ ${#files[@]} -gt 0 ]] || files=(av1_rice_bug av2_leaf_roller av3_rice_disease heldout_av4 heldout_av5)
for n in "${files[@]}"; do
  src="$ROOT/media/$n.mp4"; dst="$OUT/$n.mp4"
  [[ -s "$src" ]] || { echo "[prepare] SKIP $n: missing $src" >&2; continue; }
  [[ -s "$dst" && "$dst" -nt "$src" ]] && continue
  echo "[prepare] $n -> stream_cache ($FPS fps, no B-frames, 1 s GOP)"
  nice -n 15 ffmpeg -y -hide_banner -loglevel error -i "$src" -an \
    -vf "fps=$FPS,scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2" \
    -c:v libx264 -preset veryfast -crf 23 -maxrate 4M -bufsize 4M -pix_fmt yuv420p \
    -bf 0 -g "$FPS" -keyint_min "$FPS" -sc_threshold 0 -threads 6 -movflags +faststart -f mp4 "$dst.tmp"
  mv "$dst.tmp" "$dst"
done
