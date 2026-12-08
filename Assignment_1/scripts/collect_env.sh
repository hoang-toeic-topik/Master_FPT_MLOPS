#!/usr/bin/env bash
# Record the actual host environment (dev laptop or CPU deployment server) to reports/env/.
# Read-only; no sudo. Usage: scripts/collect_env.sh [label]
set -u
cd "$(dirname "$0")/.."
label="${1:-$(hostname -s)}"
mkdir -p reports/env
out="reports/env/env_${label}_$(date +%Y%m%d_%H%M%S).txt"
{
  echo "# collected_at: $(date -u +%Y-%m-%dT%H:%M:%SZ)  label: ${label}"
  echo "## os";      uname -a; (grep PRETTY_NAME /etc/os-release || true)
  echo "## cpu";     (lscpu 2>/dev/null | grep -E 'Model name|^CPU\(s\)|Thread|Core|Socket') || nproc
  echo "## cpu isa"; (grep -o -w -E 'avx2|avx512f|avx512_vnni|avx_vnni|amx_tile' /proc/cpuinfo | sort -u | tr '\n' ' '; echo)
  echo "## memory";  free -h
  echo "## disk";    df -h . | tail -1
  echo "## gpu";     (nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null || echo "no NVIDIA GPU / nvidia-smi")
  echo "## python";  (uv run --no-sync python -V 2>/dev/null || python3 -V)
  echo "## uv";      (uv --version 2>/dev/null || echo "uv not installed")
  echo "## docker";  (docker --version 2>/dev/null || echo "docker not installed")
  echo "## ffmpeg";  (ffmpeg -version 2>/dev/null | head -1 || echo "ffmpeg not installed")
  echo "## runtimes"
  uv run --no-sync python - <<'PY' 2>/dev/null || echo "python packages unavailable (run make setup)"
import importlib
for m in ("onnxruntime", "openvino", "torch", "ultralytics", "cv2", "grpc"):
    try:
        mod = importlib.import_module(m)
        extra = ""
        if m == "onnxruntime":
            extra = f" providers={mod.get_available_providers()}"
        if m == "torch":
            extra = f" cuda={mod.cuda.is_available()} threads={mod.get_num_threads()}"
        print(f"{m} {getattr(mod, '__version__', '?')}{extra}")
    except Exception as e:
        print(f"{m}: not available ({type(e).__name__})")
PY
} > "$out" 2>&1
echo "wrote $out"
