# Assignment 2 — Slide outline (rubric order)

Paths marked *(pending)* do not exist yet. Live status: `docs/REQUIREMENTS.md`.

## A2.1 Problem Description
- Evidence: `README.md`.
- Notes: Frame-level boxes are hard to act on. The goal is to turn A1 detections into grounded monitoring answers: which camera, which trend, what to inspect next — while stating uncertainty.

## A2.2 Solutions
- Evidence: `docs/ARCHITECTURE.md`.
- Notes: A bounded ReAct workflow with typed read-only tools over the A1 API and a cited knowledge base; answers must cite tool outputs.

## A2.3 ReAct workflow
- Evidence: replay/live run logs, trace IDs *(pending)*.
- Notes: Reason, act, observe, with a maximum number of iterations and tool timeouts; failures (A1 offline, invalid camera) are reported, not hidden. If only deterministic test mode was run, say so.

## A2.4 Agents Description
- Evidence: `docs/components/agents.md` *(Agent A)*.
- Notes: Orchestrator routes to Monitoring, Knowledge & Risk and Report specialists; each has defined inputs, outputs and tools.

## A2.5 Tool Calling Description
- Evidence: `src/tools/`, tool unit test log `reports/tests/`.
- Notes: Seven tools with validated arguments and structured results; risk assessment is rule-based and returns "unknown" when evidence is insufficient.

## A2.6 Use Case Flows (Sequence Diagram)
- Evidence: `docs/components/agents.md` (three Mermaid sequence diagrams).
- Notes: Most-detections camera, rice blast interpretation on CAM03, five-camera monitoring report.

## A2.7 Monitoring with LangFuse (Dashboard)
- Evidence: `reports/screenshots/langfuse_dashboard_*.png` *(BLOCKED: no credentials)*.
- Notes: Show only genuine, annotated screenshots.

## A2.8 Monitoring with LangFuse (Traces)
- Evidence: `reports/screenshots/langfuse_trace_*.png` *(BLOCKED)*.
- Notes: One trace per request; spans per agent, tool and LLM call, with latency and errors.

## A2.9 Live Evaluations with LangFuse
- Evidence: `reports/eval/*.json|csv`, scored trace screenshot *(pending/BLOCKED)*.
- Notes: Deterministic evaluators (tool selection, numeric correctness, grounding, graceful failure, latency) on labelled cases; report sample counts and per-case results.

## A2.10 Limitations
- Evidence: `README.md` (Limitations).
- Notes: Upstream detector errors and small dataset, box counts versus incidents, LLM reliability, replay versus live differences, missing Langfuse evidence if still blocked.
