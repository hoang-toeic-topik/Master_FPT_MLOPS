#!/usr/bin/env bash
# Idempotent A1 setup (no sudo): uv venv, gRPC stubs, config/.env copies, MediaMTX binary, synthetic test media, env snapshot.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
command -v uv >/dev/null || { echo "uv not found: install from https://docs.astral.sh/uv/ (user-level, no sudo)"; exit 1; }
command -v ffmpeg >/dev/null || echo "WARN: ffmpeg not found (needed for RTSP publishers and synthetic media)"
uv sync
mkdir -p logs/run reports/tests reports/benchmarks reports/figures reports/env data config
[ -f config/streams.yaml ] || cp contracts/streams.example.yaml config/streams.yaml
[ -f .env ] || cp .env.example .env
[ -f scripts/gen_proto.sh ] && bash scripts/gen_proto.sh
[ -f scripts/setup_mediamtx.sh ] && { bash scripts/setup_mediamtx.sh || echo "WARN: MediaMTX download failed (offline?)"; }
[ -f scripts/make_test_media.sh ] && bash scripts/make_test_media.sh
bash scripts/collect_env.sh "$(hostname -s)" || true
echo "[setup] done. Next: make test; make demo-mock; make import-model MODEL_DIR=/abs/path/bundle"
