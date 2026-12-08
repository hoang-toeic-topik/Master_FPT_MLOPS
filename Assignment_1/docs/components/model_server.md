# Model server (workstream M)

Separate gRPC process implementing `agrivision.v1.InferenceService` (`contracts/inference.proto`).
Stubs: `src/common/gen/` (regenerate: `scripts/gen_proto.sh`, which rewrites grpc_tools' absolute import to relative).

## Design
- `src/model_server/server.py` — one `PredictBatch` RPC = JPEG decode N frames -> letterbox each -> stack into ONE
  `[N,3,S,S]` array -> ONE forward (`net(x)` for torch, one `session.run` for ORT) -> decode -> reverse letterbox to encoded
  image px (clipped) -> multiply by `scale_to_original_x/y` -> original-frame px. Results returned in request order with
  `stream_id`/`frame_id`/`captured_at` echoed. A lock serializes forwards (single GPU worker). `max_batch` (default 5) enforced.
  `forward_latency_ms` is CUDA-synchronized for torch; for ORT it is the `run()` wall time (outputs are on host when it returns).
- Class names come only from the bundle manifest and are cross-checked against `.pt` names / ONNX metadata (mismatch = fail).
- Backends (`backends.py`): `onnx` (ORT CUDA EP, CPU EP), `torch` (Ultralytics checkpoint as nn.Module, FP32/FP16),
  `onnx-trt` (ORT TensorRT EP, FP16 with `--half`, optimization profile min 1 / opt 5 / max 5 at 640, engine cached in `<model-dir>/trt_cache/`), `openvino` (optional, not installed),
  `mock` (deterministic, seeded by `stream_id:frame_id`, `model_id=mock-detector`, `runtime=mock`, `is_mock=true`, class names
  from `src/model_server/mock_manifest.json` placeholders or `--mock-manifest`).
- Real backends raise `ModelBundleError` if model dir/manifest/weights are absent. No silent mock fallback.
- `client.py` — `InferenceClient(target).predict_batch(packets, conf=0, iou=0) -> (list[PredictedFrame], meta)`,
  `get_model_info()`, `health()`; deadline `timeout_s` (5 s), retries 0 by default, `ModelServerError` with gRPC code;
  verifies result count and per-index id association.

## Commands
```bash
uv run python -m src.model_server.server --model-dir models/current --backend onnx --device cuda --port 50051   # default
uv run python -m src.model_server.server --model-dir models/current --backend torch --device cuda --half
uv run python -m src.model_server.server --backend mock                                                       # demo-mock
scripts/start_model_server.sh          # env MODEL_DIR / MODEL_BACKEND / MODEL_DEVICE / MODEL_HALF / MODEL_GRPC_PORT
uv run python scripts/import_model.py --model-dir /abs/path/to/colab_bundle
uv run python scripts/export_optimize.py --model-dir models/current --formats onnx,onnx_fp16 --e2e
nice -n 19 uv run python scripts/benchmark_model.py --model-dir models/current \
   --configs torch-cpu,torch-cuda,torch-cuda-fp16,onnx-cpu,onnx-cuda --batch 1,5 --warmup 10 --iters 50 --trials 3 \
   [--images <held-out dir>] --tag rice_yolo26n
uv run pytest -q tests/test_model_preprocess.py tests/test_grpc_contract.py
```

## ONNX output findings (base yolo26n, Ultralytics 8.4.229, verified)
- Ultralytics 8.4.229 supports YOLO26; `yolo26n.pt` sha256 `9b09cc8b...4fef`, 5,544,453 B.
- Default `export(format="onnx", dynamic=True)`: input `images [batch,3,height,width]` float32; output
  `output0 [batch, 84, anchors]` (= 4 box `cx,cy,w,h` in letterbox px + 80 class scores, sigmoid applied); opset 18;
  metadata `end2end: 'False'`; **NMS is NOT embedded** — the exporter sets `model.end2end = (nms is False)`, so the NMS-free
  one2one head is used only with `export(..., nms=False)` (our `--e2e`), giving `[batch, max_det, 6]` = `x1,y1,x2,y2,score,class`.
  The server decoder handles both layouts (class-aware NMS for the raw layout). File size 10,401,430 B (FP32).
- The torch backend switches the YOLO26 head to `end2end=True` → output `(N, 1000, 6)` (verified), no host NMS.
- Parity (CPU, bus.jpg/zidane.jpg): ONNX raw+NMS vs Ultralytics `predict` found the same objects/classes
  (bus 0.90 vs 0.88; persons 0.56–0.85 vs 0.66–0.87; tie 0.59 vs 0.58), largest box within ~10 px. Differences come
  from one2many+NMS vs one2one head and square vs rect letterbox. Not a formal accuracy measurement.

## Measured (BASE COCO weights, smoke runs only — tiny iteration counts, laptop shared with other agents, `nice -n 19`)
Raw: `reports/model/base_yolo26n_smoke_20261207_172800.{json,csv}` (CPU, 4 threads, 5 iters × 2 trials),
`reports/model/base_yolo26n_gpu_smoke_20261207_172831.{json,csv}` (RTX 3050, 5 iters × 2 trials).

| config | imgsz | batch | forward p50 ms | e2e p50 ms |
|---|---|---|---|---|
| onnx-cpu fp32 | 640 | 1 / 5 | 69.5 / 378.6 | 87.4 / 484.0 |
| torch-cpu fp32 | 640 | 1 / 5 | 135.7 / 698.2 | 147.8 / 794.6 |
| onnx-cpu fp32 | 320 | 1 / 5 | 21.7 / 94.3 | 25.9 / 112.2 |
| torch-cuda fp32 | 640 | 1 / 5 | 21.0 / 25.0 | 36.3 / 135.1 |
| torch-cuda fp16 | 640 | 1 / 5 | 17.8 / 20.8 | 50.6 / 191.0 |
| onnx-cuda fp32 | 640 | 1 / 5 | 10.2 / 36.6 | 20.2 / 332.6 |

Batch-5 GPU forward ≈ batch-1 forward → batching is real. e2e at batch 5 was dominated by host preprocessing
(this run used the old numpy `to_chw_batch` ~119 ms/5 imgs and raw-layout NMS for ONNX); preprocessing was then switched to
`cv2.dnn.blobFromImages` and the torch head to end2end. **These smoke numbers must be re-run** with the commands above
(more iterations) — they are not final results and are not the rice model.

## TensorRT (installed 2026-12-07, user-approved, venv only)
- Packages: `tensorrt-cu13==10.16.1.11`, `tensorrt-cu13-libs==10.16.1.11`, `tensorrt-cu13-bindings==10.16.1.11` pulled from the
  `nvidia` index (`https://pypi.nvidia.com`) set to `explicit` in `pyproject.toml` (`[[tool.uv.index]]` / `[tool.uv.sources]`). Download 3.5 GiB,
  `tensorrt_libs` 4.3 GB on disk; free disk went from 23 GB to 19 GB. ORT 1.32's TRT EP links `libnvinfer.so.10`; `backends.preload_tensorrt_libs()`
  loads the pip libs (RTLD_GLOBAL) so there's no need for LD_LIBRARY_PATH.
- Verified: session providers `['TensorrtExecutionProvider','CUDAExecutionProvider','CPUExecutionProvider']`, runtime `onnxruntime-tensorrt-fp16`.
  First engine build took 330 s (under `nice -n 19`, laptop busy); engine `trt_cache/..._fp16_sm86.engine` is 7,812,508 B; later sessions reuse the cache.
- Smoke (BASE COCO weights, 640, 5 warmup + 10 iters × 2 trials), `reports/model/base_yolo26n_coco_trt_smoke_20261207_223341.{json,csv}`:

| config | forward p50 b1 / b5 (ms) | e2e p50 b1 / b5 (ms) | img/s b1 / b5 |
|---|---|---|---|
| onnx-cuda fp32 | 7.5 / 30.9 | 20.0 / 85.6 | 49.8 / 58.2 |
| trt-fp16 (ORT TRT EP) | 4.2 / 14.9 | 10.7 / 76.7 | 93.7 / 63.1 |
| torch-cuda-fp16 | 14.3 / 15.9 | 25.5 / 94.5 | 39.2 / 51.7 |

  Detection agreement vs onnx-cuda FP32 on bus.jpg+zidane.jpg (8 detections): trt-fp16 matched 8/8 with mean |Δconf| 0.0006;
  torch-cuda-fp16 matched 8/8 with mean |Δconf| 0.048 (it uses the one2one head, the ONNX path uses one2many+NMS). Only 2 images, so this is not an accuracy measurement.
  At batch 5, e2e is dominated by host-side letterbox preprocessing + NMS on the raw (non-e2e) ONNX layout, not by the forward pass.
  `gpu_max_alloc_mib` only tracks the torch allocator (0 for ORT rows).

## Triton
Not run. See `infra/triton/README.md` and `infra/triton/model_repository/agrivision_yolo26n/config.pbtxt` (ONNX, dynamic batching max 5).

## Limitations / not done
- TensorRT engine via Ultralytics `export(format="engine")` not tried; the ORT TensorRT EP engine cache is used instead. TRT profile is fixed to 640 input (other imgsz need a rebuild).
- FP32 vs FP16 accuracy delta (`--images`, agreement metric) and `ultralytics val` not yet run.
- Torch FP16 uses `model.half()` (runtime precision; file size unchanged). ONNX FP16 file via `--formats onnx_fp16` (untested).
