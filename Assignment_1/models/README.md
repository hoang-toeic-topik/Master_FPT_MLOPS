# models/

Only the two fine-tuned bundles (`agrivision-yolo26n-2026-12-07-v4-run1/`, `v3/`) are in git. All other weights are git-ignored.

- `base/` — OFFICIAL Ultralytics `yolo26n.pt` (COCO, 80 classes) + `yolo26n.onnx` + `manifest.json` with
  `model_id: yolo26n-coco-base`. Used only to validate loading/export/benchmark paths. **Not the rice model.**
- `<model_id>-<model_version>/` — bundles installed by `scripts/import_model.py`.
- `current` — symlink re-pointed atomically by the import script; the server loads `--model-dir models/current`.

Colab bundle must contain: `best.pt` (required), `manifest.json` (required, see `contracts/model_manifest.schema.json`,
`files.best_pt.sha256` required), optional `last.pt`, `best.onnx` (dynamic batch, exported with `nms=False` for the
NMS-free YOLO26 head), `data.yaml`. Example: `manifest.example.json`.

```bash
uv run python scripts/import_model.py --model-dir /abs/path/to/bundle
uv run python scripts/export_optimize.py --model-dir models/current --formats onnx   # writes optimized/model_640.onnx
```

> **Do not serve the Colab `best.onnx`.** It was exported with `nms=False` (one2one head); on the server
> path (letterbox + server-side NMS) it scores mAP50 0.168 / mAP50-95 0.108
> (`reports/model/rice_yolo26n_eval_server_paths.json`, `onnx-cuda_one2one(best.onnx)`). Serve
> `optimized/model_640.onnx` (one2many + NMS): mAP50 0.609 / mAP50-95 0.469 on the same eval. Torch val on the
> 51-image test subset: mAP50 0.772 / mAP50-95 0.526 (`reports/model/rice_yolo26n_val_precision.json`).
> The ONNX backends default to `optimized/model_640.onnx` and fall back to `best.onnx` only if it is absent.
