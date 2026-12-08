# Slides: AgriVision AI individual report (Assignment 1 + 2)

Files:
- `AgriVision_AI_Individual_Report.pptx` / `.pdf`: the deck.
- `build_deck.py`: generates the deck (diagrams/charts via matplotlib, layout via python-pptx) from evidence files.
- `assets/`: generated diagrams and charts (architecture, pipeline, batch histogram, ReAct flow, use-case sequences, eval).

## Rebuild

```bash
cd slides
uv venv && . .venv/bin/activate
uv pip install python-pptx matplotlib defusedxml
python build_deck.py
```
The PDF is exported from the PPTX (e.g. `soffice --headless --convert-to pdf AgriVision_AI_Individual_Report.pptx`).
`.venv/` and `qa/` (preview renders) are git-ignored. Slides whose evidence is missing are rendered as clearly marked PENDING boxes.

## Evidence -> slide mapping

Paths are relative to `../Assignment_1` (A1) or `../Assignment_2` (A2).

| Evidence | Slides |
|---|---|
| A1 `models/**/manifest.json` (training metrics) | model / training |
| A1 `reports/model/*.json` (real model, `is_base_coco == false`), `reports/model/base_*smoke*.json` | A1.6, A1.7 (CPU vs CUDA, FP32 vs FP16, ONNX/TensorRT) |
| A1 `reports/benchmarks/pipeline_*.json` (`is_mock == false`) | A1.7, A1.8 (1/3/5 streams, sustained run) |
| A1 `reports/pipeline/dashboard_*.png`, `reports/screenshots/dashboard_*.png` | dashboard |
| A1/A2 `reports/tests/pytest_*.txt` | testing |
| A2 `reports/use_cases/*.json` | A2.3 (ReAct runs) |
| A2 `reports/langfuse/*.png` or `reports/screenshots/langfuse_*.png`, `reports/runtime/traces.jsonl` | A2.7, A2.8, A2.9 |
| A2 `reports/evaluation/replay_summary.json`, `replay_scores.csv`, `live_summary.json` | A2.9 (evaluation) |
| A1 `reports/demo/*.mp4` (+ PNG key frame as poster) | last slide: embedded demo video |
