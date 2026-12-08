# Langfuse screenshot guide (A2.7 Dashboard, A2.8 Traces, A2.9 Live evaluations)

Status: BLOCKED until Langfuse credentials exist in `.env`. Reproduce:
```bash
cd /home/hello/project/master/MLOPS/Assignment_2
uv run python scripts/check_langfuse.py --send-test-trace       # expect auth_check: True
uv run python scripts/evaluate.py --mode replay --out reports/evaluation/   # traces + eval.* scores
# (live) start A1, set A2_MODE=live, then: uv run python scripts/evaluate.py --mode live --out reports/evaluation/
```
Save to `reports/screenshots/langfuse/`. Before saving, hide keys, the account email and the org/project IDs.

| File | Page | Must show | Annotation key |
|---|---|---|---|
| a2_7_dashboard.png | Home dashboard (last 1h) | trace count, latency, model usage, scores chart | 1 trace volume, 2 latency p50/p95, 3 model/provider, 4 score averages |
| a2_8_trace_list.png | Tracing, then Traces, filtered by tag `mode:replay` | trace names, tags, session id, latency, scores column | 1 tags (mode/llm/dataset), 2 session, 3 latency, 4 scores |
| a2_8_trace_tree.png | One UC1 trace detail | agent root, specialist spans, tool observations, generation with model/tokens | 1 orchestrator, 2 specialist, 3 tool input/output, 4 generation (model, tokens if reported), 5 error level if any |
| a2_8_trace_edge.png | E03 (CAM09) or L03 (A1 offline) trace | ERROR-level tool span and graceful answer | 1 failed tool, 2 final answer |
| a2_9_scores_on_trace.png | Trace detail, Scores tab | eval.* scores with comments | 1 score name, 2 value, 3 comment |
| a2_9_scores_analytics.png | Scores / dashboard score widgets | distribution of eval.task_success etc. | 1 metric, 2 sample count |
