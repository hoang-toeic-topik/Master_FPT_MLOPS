# Triton migration path (NOT executed)

Status: **Triton Inference Server was not run.** Docker on this laptop has no NVIDIA container runtime and the
Triton image (~15 GB) exceeds free disk. The deployed serving layer is the separate gRPC process
`src/model_server/server.py` (contract `contracts/inference.proto`).

Migration steps:
1. `uv run python scripts/export_optimize.py --model-dir models/current --formats onnx --e2e`
   then copy `models/current/optimized/model_640_e2e.onnx` to `model_repository/agrivision_yolo26n/1/model.onnx`.
2. Adjust `config.pbtxt` output dims to the actual ONNX output (inspect with `onnx`), class names stay in the manifest.
3. `docker run --gpus all -p 8003:8001 -v $PWD/infra/triton/model_repository:/models nvcr.io/nvidia/tritonserver:<ver>-py3 tritonserver --model-repository=/models`
   (requires nvidia-container-toolkit). Map Triton gRPC to 8003 per contracts README.
4. Replace the transport in `src/model_server/client.py` with `tritonclient.grpc` (`infer` on input `images`
   [N,3,640,640]); keep letterbox/decode/coordinate reversal from `src/model_server/preprocess.py` client-side.
   Dynamic batching then merges requests server-side (max 5), replacing the worker's micro-batching or complementing it.
