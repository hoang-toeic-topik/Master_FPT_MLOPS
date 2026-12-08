#!/usr/bin/env bash
# Start the gRPC model server. Env: MODEL_DIR (models/current), MODEL_BACKEND (onnx|torch|onnx-trt|mock),
# MODEL_DEVICE (cuda|cpu), MODEL_GRPC_PORT (50051), MODEL_HALF=1 for FP16 (torch CUDA).
set -euo pipefail
cd "$(dirname "$0")/.."
ARGS=(--model-dir "${MODEL_DIR:-models/current}" --backend "${MODEL_BACKEND:-onnx}" --device "${MODEL_DEVICE:-cuda}"
      --port "${MODEL_GRPC_PORT:-50051}" --host "${MODEL_HOST:-127.0.0.1}" --max-batch 5)
[ "${MODEL_HALF:-0}" = "1" ] && ARGS+=(--half)
exec uv run python -m src.model_server.server "${ARGS[@]}" "$@"
