# AgriVision AI - Assignment 1 (owner: Agent Q). No target needs sudo.
# Target host: this Ubuntu laptop (RTX 3050 Laptop 4 GB, CUDA). CPU baselines measured on the same host.
# Delegates to scripts owned by other agents; a missing script fails with a clear message (exit 3).
SHELL := /bin/bash
UV ?= uv
PY := $(UV) run --no-sync python
NICE ?= nice -n 10
A1_API_PORT ?= 8001
MODEL_GRPC_PORT ?= 50051
LOGS := logs
RUN := $(LOGS)/run
MODEL_DIR ?=
DURATION ?= 60
STREAM_ARGS ?=
FORMATS ?= onnx,onnx_fp16
BENCH_CONFIGS ?= torch-cpu,torch-cuda,torch-cuda-fp16,onnx-cpu,onnx-cuda
PIPE_ARGS ?=

define require
	@test -f $(1) || { echo "ERROR: $(1) not found yet (owned by another agent) - see docs/STATUS.md"; exit 3; }
endef

.PHONY: help setup test test-integration demo-mock import-model demo benchmark benchmark-model \
        benchmark-pipeline plots streams-start streams-stop streams-health health logs stop media collect-env model-server export-optimize

help: ## list targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*##/\t/'

setup: ## idempotent: uv sync, gRPC stubs, config/.env, MediaMTX, synthetic media, env snapshot
	bash scripts/setup.sh

test: ## unit + contract tests; integration tests skip cleanly if prerequisites are missing; log saved
	@mkdir -p reports/tests
	set -o pipefail; $(NICE) $(UV) run --no-sync pytest -q -rs 2>&1 | tee reports/tests/pytest_$$(date +%Y%m%d_%H%M%S).txt

test-integration: ## only tests marked 'integration'
	$(NICE) $(UV) run --no-sync pytest -q -rs -m integration

demo-mock: ## MOCK model server + run_a1 (mock, file, synthetic) - not real detections; Ctrl-C stops both (DEMO_DURATION=s optional)
	MODEL_GRPC_PORT=$(MODEL_GRPC_PORT) A1_API_PORT=$(A1_API_PORT) bash scripts/demo_mock.sh

model-server: ## start model server in foreground (MODEL_BACKEND=onnx|torch|onnx-trt|mock MODEL_DEVICE=cuda|cpu MODEL_HALF=1 MODEL_ONNX_PATH=...)
	MODEL_ONNX_PATH="$${MODEL_ONNX_PATH:-$$( [ -f models/current/optimized/model_640.onnx ] && echo models/current/optimized/model_640.onnx )}" bash scripts/start_model_server.sh

export-optimize: ## export ONNX/FP16/INT8 variants of models/current (FORMATS=onnx,onnx_fp16,...)
	$(PY) scripts/export_optimize.py --model-dir models/current --formats $(FORMATS)

import-model: ## make import-model MODEL_DIR=/abs/path/to/model_bundle
	@test -n "$(MODEL_DIR)" || { echo "usage: make import-model MODEL_DIR=/abs/path/to/bundle"; exit 2; }
	$(PY) scripts/import_model.py --model-dir "$(MODEL_DIR)"

demo: ## real model server + MediaMTX streams + run_a1 (A1_DEMO_MODE=simulated|real); fails if no imported weights
	MODEL_GRPC_PORT=$(MODEL_GRPC_PORT) STREAM_ARGS="$(STREAM_ARGS)" bash scripts/demo.sh

benchmark: benchmark-model benchmark-pipeline plots ## model + pipeline benchmarks + charts

benchmark-model: ## CPU vs CUDA FP32/FP16, ONNX/TensorRT model benchmarks -> reports/model/
	nice -n 5 $(PY) scripts/benchmark_model.py --model-dir models/current --configs $(BENCH_CONFIGS) --batch 1,5

benchmark-pipeline: ## 1/3/5 streams + sustained 5-stream run with one restart (PIPE_ARGS="--backend mock" for a MOCK smoke)
	$(PY) scripts/benchmark_pipeline.py --duration $(DURATION) $(PIPE_ARGS)

plots: ## charts from reports/model + reports/benchmarks -> reports/figures/
	$(PY) scripts/plot_benchmarks.py

media: ## synthetic, clearly labelled test media
	bash scripts/make_test_media.sh

streams-start: ## MediaMTX + looped FFmpeg RTSP publishers (STREAM_ARGS="--synthetic --simulate-phones --lan")
	$(call require,scripts/start_streams.sh)
	bash scripts/start_streams.sh $(STREAM_ARGS)

streams-stop: ## stop MediaMTX + publishers (pid files in logs/streaming/)
	$(call require,scripts/stop_streams.sh)
	bash scripts/stop_streams.sh

streams-health: ## per-stream publisher/RTSP health
	$(call require,scripts/stream_health.py)
	$(PY) scripts/stream_health.py

collect-env: ## record actual host specs (CPU/RAM/disk/GPU/versions) to reports/env/
	bash scripts/collect_env.sh

health: ## A1 API health and stream status
	@curl -fsS http://127.0.0.1:$(A1_API_PORT)/health && echo || echo "A1 API not reachable on :$(A1_API_PORT)"
	@curl -fsS http://127.0.0.1:$(A1_API_PORT)/api/v1/streams | head -c 2000 && echo || true

logs: ## tail service logs
	@files=$$(ls $(LOGS)/*.log $(LOGS)/*/*.log 2>/dev/null); [ -n "$$files" ] && tail -n 50 -F $$files || echo "no logs in $(LOGS)/"

stop: ## stop processes started by these targets (no sudo)
	@if [ -f scripts/stop_streams.sh ]; then bash scripts/stop_streams.sh || true; fi
	@pkill -INT -f "scripts/run_a1.py" 2>/dev/null && echo "stopping run_a1" && sleep 3 || true
	@pkill -KILL -f "scripts/run_a1.py" 2>/dev/null || true
	@pkill -TERM -f "src.model_server.server" 2>/dev/null && echo "stopped model server" || true
