# models/ (weights are git-ignored)

- `base/` — OFFICIAL Ultralytics `yolo26n.pt` (COCO, 80 classes) + `yolo26n.onnx` + `manifest.json` with
  `model_id: yolo26n-coco-base`. Used only to validate loading/export/benchmark paths. **Not the rice model.**
- `<model_id>-<model_version>/` — bundles installed by `scripts/import_model.py`.
- `current` — symlink re-pointed atomically by the import script; the server loads `--model-dir models/current`.

Colab bundle must contain: `best.pt` (required), `manifest.json` (required, see `contracts/model_manifest.schema.json`,
`files.best_pt.sha256` required), optional `last.pt`, `best.onnx` (dynamic batch, exported with `nms=False` for the
NMS-free YOLO26 head), `data.yaml`. Example: `manifest.example.json`.

```bash
uv run python scripts/import_model.py --model-dir /abs/path/to/bundle
uv run python scripts/export_optimize.py --model-dir models/current --formats onnx --e2e   # if best.onnx absent
```
