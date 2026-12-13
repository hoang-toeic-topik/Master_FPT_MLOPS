# Assignment 2 — Requirements traceability (live status)

Owner: Agent Q. Last update: 2026-12-13 (A2.7–A2.9; other rows 2026-12-07). Status values: `PASS` (evidence file exists and was checked),
`PARTIAL`, `BLOCKED`, `NOT RUN`. Replay/deterministic-test results are never reported as a true LLM ReAct run or as
live A1 results.

LLM: provider configurable by environment (`LLM_PROVIDER`); none configured → clearly labelled deterministic test
planner ("rule-based-planner (NOT an LLM)").

## Individual Assignment #2 — ten report items

| ID | Original report item | Implementation path | Evidence path | Status | Blocker / notes |
|---|---|---|---|---|---|
| A2.1 | Problem Description | `README.md` (Overview), `docs/SLIDE_OUTLINE.md` §A2.1 | `README.md` | PARTIAL | Text written; finalise with real runs. |
| A2.2 | Solutions | `src/agents/`, `src/tools/`, `knowledge/` | `docs/ARCHITECTURE.md`, `docs/components/agents.md` | PARTIAL | Implemented; demonstrated only in replay + deterministic test mode. |
| A2.3 | ReAct workflow | `src/agents/graph.py`, `src/agents/runner.py` (bounded tool budget, timeouts) | `reports/use_cases/replay_20261207T222238.json`, `tests/test_agents_*.py`, `tests/test_e2e_replay_api.py` in `reports/tests/pytest_20261207_222341.txt` | PARTIAL | Loop/tool calls/observations verified with the deterministic planner only; no LLM-driven ReAct run measured (no approved provider configured). |
| A2.4 | Agents Description | `src/agents/` (Orchestrator, Monitoring, Knowledge & Risk, Report) | `docs/components/agents.md` | PARTIAL | Roles and routing documented and exercised in replay. |
| A2.5 | Tool Calling Description | `src/tools/tools.py` (7 tools, typed args, structured results) | tool calls in `reports/use_cases/replay_*.json`; `tests/test_integration_live_a1.py` (live tools vs A1 MOCK instance) | PARTIAL | Executed in replay and live-against-A1-MOCK. Live against real-model A1 pending. |
| A2.6 | Use Case Flows (Sequence Diagram) | `docs/components/agents.md` | `docs/components/agents.md` (4 Mermaid `sequenceDiagram` blocks) | PASS | Diagrams exist for the use cases; rendering checked only as Mermaid source. |
| A2.7 | Monitoring with LangFuse (Dashboard) | `src/observability/tracing.py` | `reports/langfuse/langfuse_dashboard.png` | PASS | Self-hosted Langfuse v4 (`infra/langfuse/`, `scripts/langfuse.sh`), checked 2026-12-13. Few traces so far. |
| A2.8 | Monitoring with LangFuse (Traces) | `src/observability/tracing.py` | `reports/langfuse/langfuse_trace.png` | PASS | UC3 with Gemini on live A1: agent, LLM and tool observations with time and tokens. Local JSONL copy in `reports/runtime/traces.jsonl`. |
| A2.9 | Live Evaluations with LangFuse | `src/evaluation/`, `scripts/evaluate.py`, `fixtures/eval_cases/cases.yaml` | `reports/evaluation/replay_summary.json`, `replay_results.json`, `replay_scores.csv`, `live_gemini_summary_*.json`, `evaluators.md`, `reports/langfuse/langfuse_scores.png` | PASS | 12 replay cases, deterministic evaluators all 1.0 (deterministic planner on synthetic fixtures — expected, not a quality claim). Live: 3 labelled cases with Gemini; `eval.*` scores are attached to each Langfuse trace. Small sample. |
| A2.10 | Limitations | `README.md` (Limitations), `docs/SLIDE_OUTLINE.md` §A2.10 | `README.md` | PARTIAL | Finalise with measured results. |

## Integration requirements

| ID | Requirement | Implementation path | Evidence path | Status | Blocker / notes |
|---|---|---|---|---|---|
| I1 | A2 reads A1 via read-only HTTP API (`A1_BASE_URL`) | `src/tools/a1_client.py`, `contracts/` (SHA drift test) | `tests/test_integration_live_a1.py` (4 passed vs A1 MOCK stack) in `reports/tests/pytest_20261207_222341.txt` | PARTIAL | Wiring verified with A1 MOCK detector; real-model A1 pending. |
| I2 | Replay mode independent of A1 | `fixtures/events/` (SYNTHETIC), `make demo-replay` | `reports/use_cases/replay_*.json` | PASS | Verified 2026-12-07 (`make demo-replay`, bounded run). |
| I3 | Edge cases: no detections, stale, invalid camera, A1 offline, low confidence | `src/tools/`, `fixtures/eval_cases/` | `reports/evaluation/replay_results.json`, `tests/test_agents_usecases.py` | PARTIAL | Replay only. |
