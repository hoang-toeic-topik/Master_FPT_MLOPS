# Assignment 2 — Architecture

## ReAct graph
```mermaid
flowchart TD
  U[User / Web UI :8002] --> API[FastAPI /api/v1/ask]
  API --> O["Orchestrator (ReAct)<br/>reason → choose action → observe<br/>max iterations + tool timeouts"]
  O -->|route| MON[Monitoring Agent]
  O -->|route| KR[Knowledge & Risk Agent]
  O -->|route| REP[Report Agent]
  MON --> T1[get_stream_status] & T2[get_detection_history] & T3[aggregate_detections]
  KR --> T4[search_pest_knowledge] & T5[assess_risk] & T7[get_weather optional]
  REP --> T6[generate_report]
  T1 & T2 & T3 --> A1[(A1 read-only HTTP API<br/>or replay fixtures)]
  T4 --> KB[(knowledge/ cited notes)]
  O --> ANS[Grounded answer + sources + tool-call summary + trace id]
  O -. spans/scores .-> LF[(Langfuse)]
```

- LLM: provider configured by environment; deterministic test mode (rule-based planner, labelled; not reported as an LLM run) when none is approved.
- Bounded loop: maximum iterations/tool calls, per-tool timeout, argument validation (typed schemas), graceful degradation (A1 offline → explicit "unavailable", never invented data).
- Tool outputs are treated as untrusted data; tools are read-only (A1 GET endpoints, local report storage).
- Observability: one trace per request; spans per agent/tool/LLM generation; tags for mode (live/replay/mock); scores from live evaluators (Agent E). Telemetry failures do not crash the agent.
- Sequence diagrams for the three required use cases: `docs/components/agents.md` (Agent A).
- Contract: `contracts/detection_event.schema.json` is a versioned copy of A1's schema (SHA-256 drift test).
