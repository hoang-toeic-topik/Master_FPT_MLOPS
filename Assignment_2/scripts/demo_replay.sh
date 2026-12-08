#!/usr/bin/env bash
# REPLAY demo (owner: Agent Q): runs the 3 required use cases on SYNTHETIC replay fixtures via the CLI (saved to
# reports/use_cases/), then serves the A2 API + UI in replay mode on 127.0.0.1:${A2_API_PORT:-8002}.
# Replay fixtures are synthetic; with no LLM configured the deterministic test planner is used (NOT an LLM run).
# DEMO_DURATION=<s> bounds the server run (smoke test). Ctrl-C stops it.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
export A2_MODE=replay
echo "[demo-replay] MODE: REPLAY (SYNTHETIC fixtures in fixtures/events/)"
uv run --no-sync python scripts/ask.py --use-cases --mode replay
echo "[demo-replay] UI: http://127.0.0.1:${A2_API_PORT:-8002}/"
CMD=(uv run --no-sync python scripts/run_a2.py --mode replay)
set +e
if [ -n "${DEMO_DURATION:-}" ]; then
  timeout --signal=INT --kill-after=10 "$DEMO_DURATION" "${CMD[@]}"; rc=$?; [ "$rc" = 124 ] && rc=0
else
  "${CMD[@]}"; rc=$?
fi
exit "$rc"
