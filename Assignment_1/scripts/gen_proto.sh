#!/usr/bin/env bash
# Regenerate gRPC/protobuf stubs from contracts/inference.proto into src/common/gen.
# grpc_tools emits `import inference_pb2 as ...` (absolute, top-level); we rewrite it
# to a package-relative import so `src.common.gen` works as a package.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=src/common/gen
mkdir -p "$OUT"
uv run python -m grpc_tools.protoc -I contracts \
  --python_out="$OUT" --pyi_out="$OUT" --grpc_python_out="$OUT" contracts/inference.proto
sed -i 's/^import inference_pb2 as /from . import inference_pb2 as /' "$OUT/inference_pb2_grpc.py"
[ -f "$OUT/__init__.py" ] || echo '"""Generated from contracts/inference.proto by scripts/gen_proto.sh. Do not edit."""' > "$OUT/__init__.py"
echo "stubs generated in $OUT"
