# Assignment 2 — Evidence checklist

Labels: LIVE (A1 with real model), LIVE-MOCK (A1 with mock detector), REPLAY (synthetic fixtures),
DET (deterministic test planner, not an LLM), LLM (configured provider).

| Rubric | Evidence | Path | Label | Present |
|---|---|---|---|---|
| A2.3/A2.5 | 3 use cases + edge cases, tool calls, answers | `reports/use_cases/replay_*.json` | REPLAY + DET | [x] |
| A2.3/A2.5 | Same with LLM planner | `reports/use_cases/<llm>_*.json` | LLM | [ ] |
| A2.5/I1 | Live tools + agent vs A1 instance (test log) | `reports/tests/pytest_*.txt` (`test_integration_live_a1.py`) | LIVE-MOCK | [x] |
| A2.5/I1 | Live use cases vs real-model A1 | `reports/use_cases/live_*.json` | LIVE | [ ] |
| A2.6 | Mermaid sequence diagrams (≥3) | `docs/components/agents.md` | — | [x] |
| A2.7 | Annotated Langfuse dashboard screenshot | `reports/screenshots/langfuse_dashboard_*.png` | LLM/DET | [ ] BLOCKED (credentials) |
| A2.8 | Annotated Langfuse trace screenshot | `reports/screenshots/langfuse_trace_*.png` | LLM/DET | [ ] BLOCKED |
| A2.9 | Evaluator definitions + per-case results + summary | `reports/evaluation/evaluators.md`, `replay_results.json`, `replay_scores.csv`, `replay_summary.json` | REPLAY + DET | [x] |
| A2.9 | Scores visible on Langfuse traces | screenshot | — | [ ] BLOCKED |
| A2.9 | Live-A1 evaluation | `reports/evaluation/live_*` | LIVE | [ ] |
| tests | Test log | `reports/tests/pytest_*.txt` | — | [x] |
