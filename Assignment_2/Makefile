# AgriVision AI - Assignment 2 (owner: Agent Q). No target needs sudo.
# LLM provider configurable by env; deterministic test mode when no approved LLM is configured.
SHELL := /bin/bash
UV ?= uv
PY := $(UV) run --no-sync python
NICE ?= nice -n 10
A2_API_PORT ?= 8002
A1_BASE_URL ?= http://127.0.0.1:8001
LOGS := logs
EVAL_MODE ?= replay
ASK_MODE ?= replay

define require
	@test -f $(1) || { echo "ERROR: $(1) not found yet (owned by another agent) - see Assignment_1/docs/STATUS.md"; exit 3; }
endef

.PHONY: help setup test test-integration demo-replay demo evaluate use-cases check-langfuse health logs stop

help: ## list targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*##/\t/'

setup: ## idempotent: uv sync, .env from template, report folders
	bash scripts/setup.sh

test: ## unit + contract tests (integration tests skip if A1 not running); log saved
	@mkdir -p reports/tests
	set -o pipefail; $(NICE) $(UV) run --no-sync pytest -q -rs 2>&1 | tee reports/tests/pytest_$$(date +%Y%m%d_%H%M%S).txt

test-integration: ## live tests against a running A1 (A1_BASE_URL)
	A1_BASE_URL=$(A1_BASE_URL) $(NICE) $(UV) run --no-sync pytest -q -rs -m integration

demo-replay: ## REPLAY (SYNTHETIC fixtures): 3 use cases via CLI + API/UI on :8002 (DEMO_DURATION=s optional)
	A2_API_PORT=$(A2_API_PORT) bash scripts/demo_replay.sh

demo: ## LIVE A1 mode (start A1 first: cd ../Assignment_1 && make demo or make demo-mock)
	@curl -fsS $(A1_BASE_URL)/health >/dev/null || { echo "A1 not reachable at $(A1_BASE_URL)"; exit 4; }
	A1_BASE_URL=$(A1_BASE_URL) $(PY) scripts/run_a2.py --mode live

evaluate: ## labelled evaluation cases (EVAL_MODE=replay|live) -> reports/evaluation/
	$(PY) scripts/evaluate.py --mode $(EVAL_MODE) --out reports/evaluation

use-cases: ## run the 3 required use cases via CLI (ASK_MODE=replay|live) -> reports/use_cases/
	$(PY) scripts/ask.py --use-cases --mode $(ASK_MODE)

check-langfuse: ## verify Langfuse credentials without printing secrets
	$(PY) scripts/check_langfuse.py

health: ## A2 + A1 health
	@curl -fsS http://127.0.0.1:$(A2_API_PORT)/health && echo || echo "A2 API not reachable on :$(A2_API_PORT)"
	@curl -fsS $(A1_BASE_URL)/health && echo || echo "A1 not reachable at $(A1_BASE_URL) (replay mode still works)"

logs: ## tail logs
	@ls $(LOGS)/*.log >/dev/null 2>&1 && tail -n 50 -F $(LOGS)/*.log || echo "no logs in $(LOGS)/"

stop: ## stop A2
	@pkill -f "scripts/run_a2.py" 2>/dev/null && echo "stopped A2" || echo "A2 not running"
