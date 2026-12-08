#!/usr/bin/env bash
# Idempotent A2 setup (no sudo): uv venv, .env from template, report folders.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
command -v uv >/dev/null || { echo "uv not found: install from https://docs.astral.sh/uv/ (user-level, no sudo)"; exit 1; }
uv sync
mkdir -p logs reports/tests reports/evaluation reports/use_cases reports/runtime
if [ ! -f .env ] && [ -f .env.example ]; then cp .env.example .env; fi
echo "[setup] done. Next: make test; make demo-replay (no A1 needed) or start A1 then make demo"
