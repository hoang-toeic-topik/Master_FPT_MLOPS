# Assignment 1 — Slide outline (rubric order)

Each slide lists evidence/figures. Paths marked *(pending)* do not exist yet; do not show placeholder numbers.
Live status: `docs/REQUIREMENTS.md`.

## A1.1 Problem Description
- Evidence: `README.md` (Overview).
- Notes: Rice pests and diseases cause yield loss; manual scouting is slow. We study whether a compact detector can monitor several close-up camera feeds in near real time on a single 4 GB laptop GPU. Users are field technicians; scope excludes drone imagery and diagnosis.

## A1.2 Solutions
- Evidence: `docs/ARCHITECTURE.md` (component diagram).
- Notes: We fine-tune the official YOLO26n checkpoint by transfer learning, freezing the first layers because the dataset is small. Inference is decoupled: ingestion, prediction and rendering run as separate workers around bounded queues, and the model runs in a separate gRPC server.

## A1.3 Data Collection
- Evidence: Roboflow "rice-disease-and-pest" (label-knoos, CC BY 4.0); `scripts/coco_to_yolo.py`; `conversion_report.json` and sample annotated images *(pending, Colab)*.
- Notes: The dataset provides COCO JSON bounding boxes for four classes. Our converter validates class mapping, clips or drops invalid boxes, detects missing/corrupt images and duplicate or variant images across splits. No peer-reviewed paper for this dataset was verified.

## A1.4 Finetune Yolo26 model
- Evidence: `training/AgriVision_YOLO26_Training.ipynb`, results/curves/confusion matrix, `models/<bundle>/manifest.json` *(pending)*.
- Notes: Configuration: imgsz 640, freeze 10, up to 50 epochs with patience 10, seed 42. Report actual epochs completed and test-split precision, recall, mAP50 and mAP50-95; the small test split implies wide uncertainty.

## A1.5 Inference System Architecture
- Evidence: `docs/ARCHITECTURE.md`, dashboard screenshot *(pending)*, integration test log `reports/tests/`.
- Notes: Five sources publish via MediaMTX; one receiver per stream resizes frames into per-stream bounded Queue 1; the prediction worker micro-batches up to five frames into one gRPC call; results go to Queue 2, the renderer and the SQLite event store. Triton was not used for documented resource reasons.

## A1.6 Hardware acceleration
- Evidence: `reports/model/` (CPU vs CUDA), `reports/env/env_devlaptop_*.txt` *(benchmarks pending)*.
- Notes: Compare CPU FP32 and CUDA FP32 with the same model, images, warm-up and synchronised timing; report the measured speed-up only.

## A1.7 Model compression/Batch processing
- Evidence: `reports/model/` (FP16, ONNX/TensorRT, batch 1 vs 5), batch-size distribution from `reports/benchmarks/` *(pending)*.
- Notes: FP16 reduces latency and memory on the GPU; file size and runtime precision are reported separately, with the accuracy difference on the same held-out images. Batching is real: one forward pass per gRPC request.

## A1.8 Performance Testing
- Evidence: `scripts/benchmark_pipeline.py`, `reports/benchmarks/*.json|csv`, `reports/figures/*.png` *(pending)*.
- Notes: 1 vs 3 vs 5 streams and a sustained five-stream run with one input disconnected. Metrics: per-stream inferred FPS, p50/p95 model and end-to-end latency, drop rate, queue depth, CPU/GPU utilisation. If the 25 FPS target is missed, state the bottleneck and the mitigation tested.
