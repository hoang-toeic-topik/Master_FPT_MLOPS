# Assignment 1 — Architecture

## Component diagram
```mermaid
flowchart LR
  subgraph Sources["5 independent AV sources"]
    AV1["AV1 file loop → RTSP"]
    AV2["AV2 file loop → RTSP"]
    AV3["AV3 file loop → RTSP"]
    AV4["AV4 phone WebRTC/WHIP"]
    AV5["AV5 phone WebRTC/WHIP"]
  end
  Sources --> MTX[MediaMTX :8554/:8889]
  MTX --> I["Ingestion: 1 receiver thread per stream<br/>decode, sample infer_fps, resize, reconnect"]
  I --> Q1["Queue 1: bounded per-stream buffers<br/>drop-oldest / stale frames, fair scheduler"]
  Q1 --> P["Prediction worker<br/>micro-batch ≤5, batch timeout"]
  P -->|"PredictBatch (gRPC, N frames → N results, same order)"| M["Model server — separate process :50051<br/>ONNX Runtime TensorRT FP16 (also PyTorch / ORT CUDA / CPU)"]
  M -->|predictions in original-frame pixels| P
  P --> Q2[Queue 2: bounded]
  Q2 -->|predictions| R["DisplayHub: 25 fps playout per stream<br/>draws the nearest prediction on each frame"]
  I -->|"every decoded frame"| R
  R -->|"one WebSocket /api/v1/ws/frames (MJPEG also available)"| UI["Web UI: 5 panels, FPS, latency, queues, mode badge"]
  P --> DB[(SQLite event store<br/>retention 7 d / 2M events)]
  DB --> API["FastAPI :8001<br/>/health /api/v1/streams /detections /aggregate /metrics"]
  API --> UI
  API --> A2["Assignment 2 (read-only)"]
```

## Key design points
- `stream_id`, `frame_id`, `captured_at` travel with every `FramePacket` (`src/common/frames.py`) through Queue 1,
  the gRPC request (`contracts/inference.proto`) and back; the server must return results in request order and echo ids.
- One gRPC call = one real batched forward pass. Letterbox reversal maps boxes to original-frame pixels.
- The live view is separate from inference: the model sees 5 frames per second per stream, the video plays at 25 fps with a 0.45 s
  playout buffer, so boxes are drawn on (nearly) the frame they were computed from. Details: `docs/components/pipeline_api_ui.md`.
- Per-stream bounded buffers prevent one stalled stream from blocking others; stale frames are dropped and counted.
- Mock mode (`--backend mock`) is deterministic and labelled `source_mode=mock`; real/demo mode fails if weights are missing.
- Component details by owners: `docs/components/*.md` (S streaming, M model server, U pipeline/API/web).

## Serving choice: Triton not used
NVIDIA Triton Inference Server was the preferred option but is **not used**: the dev laptop has no NVIDIA container
runtime and the image (~15 GB) exceeds the ~22 GB free disk. A separate gRPC model-server
process provides the same separation (batched gRPC, model repository via manifest). Migration path: export
`best.onnx` with dynamic batch → Triton `model_repository/agrivision/1/model.onnx` + `config.pbtxt`
(`max_batch_size: 5`, `dynamic_batching`), and swap the gRPC client for `tritonclient.grpc`. This is a functional
alternative, not proof of running Triton.

## Hardware / runtime
- Host: RTX 3050 Laptop 4 GB; single GPU model-server worker (avoid concurrent GPU jobs). CPU baseline on the same host.
- Runtimes compared (A1.6/A1.7): CPU FP32 vs CUDA FP32, CUDA FP16, ONNX Runtime CUDA, TensorRT EP if usable (batch profiles 1 and 5).
- Env snapshot: `reports/env/env_devlaptop_*.txt`.
