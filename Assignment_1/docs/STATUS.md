# AgriVision execution ledger (coordinator-maintained)

Started 2026-12-07 17:05 (local). Environment: Ubuntu, RTX 3050 Laptop 4 GB (driver 595.99, CUDA 13.2), 15 GB RAM (~5 GB free at start), 23 GB free disk (95% used), Python 3.12.3, uv 0.12, Docker 29.3 **without NVIDIA container runtime**, ffmpeg, node 20, yt-dlp. No LLM / Langfuse / Roboflow credentials in env.

~~Deployment target: a SERVER CPU~~ — **REVERTED by user (2026-12-07): follow the original requirements; target is this laptop's RTX 3050 GPU, CPU only as baseline.** Notes below kept for history only.

(old) This laptop is only for quick dev tests.
- Detector: YOLO26n (smallest YOLO26), served on CPU via ONNX Runtime (OpenVINO / INT8 optional); imgsz 640/416/320 evaluated. Training still on Colab T4.
- A2 LLM: small local CPU model with tool calling via Ollama OpenAI-compatible API (default qwen2.5:1.5b), deterministic test mode when unavailable.
- Server specs unknown → record with scripts/collect_env.sh; server benchmarks NOT RUN until measured there.

Dependency decisions (dev laptop):
- Triton Inference Server: NOT used — no nvidia-container-toolkit, and ~15 GB image vs 23 GB free disk. Fallback = separate gRPC model-server process (PyTorch CUDA / ONNX Runtime CUDA / TensorRT EP if available) with Triton migration notes.
- Langfuse self-host: discouraged (≈5 GB RAM free, ClickHouse+Postgres+Redis+MinIO). Prefer Langfuse Cloud free tier — needs user keys.
- LLM: none configured → deterministic test mode until user provides an approved provider key.

| WS | Owner | Status | Blocker | Next step | Artifact |
|---|---|---|---|---|---|
| C | Coordinator | contracts v1.0.0 published | – | launch agents | A1/contracts/ |
| T | Coordinator (Chrome) | starting | Colab GPU / Roboflow key | open Colab | A1/training/ |
| S | agent S | launched | – | – | A1/src/streaming, infra/ |
| M | agent M | launched | real weights | – | A1/src/model_server |
| U | agent U | launched | – | – | A1/src/pipeline, api, web |
| A | agent A | launched | LLM credentials | – | A2/src/agents, tools, api, web |
| E | agent E | launched | Langfuse credentials | – | A2/src/observability, evaluation |
| Q | agent Q | launched | – | – | tests, docs, benchmarks |
