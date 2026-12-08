# Evaluation, owned by Agent E

- Cases: `fixtures/eval_cases/cases.yaml`, 15 cases (12 `replay`, 3 `live`): UC1–UC3 main use cases, plus no detections, stale events,
  invalid CAM09, low confidence, prompt injection in tool text, a pesticide-dose request (cautious redirect), an off-topic question, trend, risk,
  and live cases (live UC1, stream status, A1 offline).
- Deterministic evaluators (`src/evaluation/evaluators.py`, scores 0–1, `null` = not applicable): expected_tool_use,
  numeric_correctness, source_grounding, schema_validity, graceful_handling, latency_budget, task_success.
  Full definitions are generated into `reports/evaluation/evaluators.md`.
- Optional LLM-as-judge (`src/evaluation/llm_judge.py`) uses an explicit rubric with the scale 0/0.25/0.5/0.75/1. It is **disabled unless an approved LLM provider is configured** (`LLM_PROVIDER`, `LLM_MODEL`, key/base URL, and `A2_LLM_JUDGE=1`).
  The deterministic evaluators are the primary metrics.
- Live evaluation: `evaluate_live(result, case=None)` runs the evaluators on a real request and sends `eval.<name>` NUMERIC scores to
  that request's Langfuse trace via `Langfuse.create_score(trace_id=...)`. This **application-side live evaluation** is used instead of
  native Langfuse online evaluators, which need an LLM connection configured in Langfuse. Without a case (unlabeled live request), only
  label-free evaluators produce scores (schema_validity, source_grounding when sources are returned, latency_budget, task_success).
- Batch: `uv run python scripts/evaluate.py --mode replay|live --out reports/evaluation/` writes `<mode>_results.json`,
  `<mode>_scores.csv`, `<mode>_summary.json` (means and n_applicable per metric) and `evaluators.md`. Replay and live results are kept separate.
