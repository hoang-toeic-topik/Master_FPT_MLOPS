# A2 agents, tools and ReAct loop

Code: `src/agents/` (graph, runner, llm, tracing adapter), `src/tools/` (A1 clients + tools), `src/api/main.py`, `web/index.html`.
Entry point: `src/agents/runner.py: run_agent(question, *, camera_ids, since, until, mode, session_id) -> AgentResult`.

## Honesty labels
| Label | Meaning |
|---|---|
| `mode=replay`, `data_label="REPLAY (SYNTHETIC fixtures)"` | Data from `fixtures/events/*.jsonl`. These are SYNTHETIC events (`source_mode: replay`), time-shifted to "now". They are not real detections. |
| `mode=live`, `data_label="LIVE A1"` | Read-only GET to A1 at `A1_BASE_URL` (default `http://127.0.0.1:8001`). |
| `llm_provider="deterministic-test"` | `LLM_PROVIDER=none` (default) or the LLM endpoint is unreachable. A **rule-based planner** produces the same tool-call structure. This is **not** an LLM ReAct run. |
| `llm_provider=openai_compatible / anthropic` | A real LLM with `bind_tools`, configured by `LLM_MODEL`, `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MAX_TOKENS`, `LLM_TIMEOUT`. |

## Roles and routing
| Agent (LangGraph node) | Responsibility | Tools it owns |
|---|---|---|
| **Orchestrator** (`orchestrator`) | Understands the question and picks tools: the LLM via `bind_tools`, or the deterministic planner using intent rules (`ranking`, `knowledge_risk`, `report`, `status`). Handles observations, enforces the budget and stops. | (selects tools only) |
| **Monitoring Agent** (`monitoring`) | Runs A1/replay queries, checks camera IDs against the known streams and applies the request's time window. Records findings: stale/offline cameras, the top pest camera, cameras with low-confidence boxes, and errors. | `get_stream_status`, `get_detection_history`, `aggregate_detections` |
| **Knowledge & Risk Agent** (`knowledge_risk`) | Retrieves knowledge-base excerpts. Builds the `assess_risk` evidence from **observed** aggregates, fetching them itself if they are missing; the fetch is logged as a tool call. Optional weather. | `search_pest_knowledge`, `assess_risk`, `get_weather` |
| **Report Agent** (`report`) | Builds the structured report using only collected tool outputs. Takes no external actions. | `generate_report` |
| `finalize` | Composes the evidence-based answer, runs the grounding check (every number in the answer must appear in tool outputs or the question) and collects source URLs. | - |

Routing: `orchestrator -> route(pending[0].owner) -> specialist -> (remaining pending ? owner : orchestrator) -> ... -> finalize -> END`.

## Tools
All tools return `ToolResult {tool, ok, data|null, error{code,message}|null, source_mode, note}`. The `note` field marks the output as untrusted data, never instructions. Error codes: `INVALID_ARGUMENT`, `NOT_FOUND`, `UNAVAILABLE`, `INTERNAL`.

| Tool | LLM-facing args (pydantic) | Result (key fields) |
|---|---|---|
| `get_stream_status` | `camera_ids: list[CAMxx]?` | `streams[{camera_id,status,last_capture_at,age_seconds,fresh,location}]`, `stale_after_seconds=300` |
| `get_detection_history` | `camera_id?, class_name?, since="-2h", until?, min_confidence? [0,1], limit 1..200` | `items[{event_id,camera_id,captured_at,source_mode,detections[{class_name,confidence}]}]`, `total_matching` |
| `aggregate_detections` | `camera_ids?, class_names?, since="-2h", until?` | `per_camera{frames_inferred, by_class{boxes,frames,incidents,mean_conf,max_conf,low_conf_boxes}, pest_boxes, pest_incidents, disease_boxes, disease_incidents}`, `ranking_by_pest_boxes`, `definitions` |
| `search_pest_knowledge` | `query (2..300 chars), class_name?, top_k 1..5` | `results[{doc,title,section,excerpt,score,sources[{title,url}],accessed}]` (BM25 over `knowledge/*.md`) |
| `assess_risk` | `camera_id, class_name, since` (evidence is injected by the specialist) | `risk_level ∈ {unknown,low,moderate,elevated}`, `indicators`, `caveats`, `rules`, `disclaimer` |
| `generate_report` | `title, focus?` | `cameras[{status,fresh,pest_boxes,classes,missing_evidence,low_confidence}]`, `risks`, `highlights`, `limitations` |
| `get_weather` | `location_name?` | `status=unavailable` unless `A2_WEATHER_LAT/LON` is set (Open-Meteo) or `A2_WEATHER_FIXTURE` is set (labelled SYNTHETIC) |

Counting definitions follow `contracts/README.md`:
- **box:** one box in one frame.
- **frame:** a frame with at least one box.
- **incident:** consecutive frames of the same (stream, class) with gaps of 10 s or less. Incidents are **not** unique pest counts.

Risk rules (transparent, in `src/tools/tools.py::_risk`):
- `unknown`: the stream is offline, there are fewer than 5 frames, all detections are below 0.40 confidence, or the data is stale with no detections.
- `low`: 0 boxes. The answer adds that absence of detections does not prove absence.
- `moderate`: at least 1 incident.
- `elevated`: at least 3 incidents or at least 20 boxes.
- A mean confidence below 0.60 caps the level at `moderate`.

## ReAct loop, budget and failure handling
- **Bounded loop:**
  - `A2_MAX_TOOL_CALLS` (default 6) is enforced in the orchestrator: extra calls are truncated, and the run finalizes when the budget is used up.
  - LangGraph `recursion_limit = 4*budget+6`.
  - Each tool call is timed; calls over `A2_TOOL_TIMEOUT` (8 s) are flagged.
  - The httpx A1 client has a 5 s timeout and the LLM has a `LLM_TIMEOUT` (60 s).
- **Malformed tool calls** from small models: `repair_tool_calls` fixes `invalid_tool_calls` JSON and `{"name":..,"arguments":..}` emitted as plain text. Unknown tool names are dropped.
- **Graceful degradation:**
  - If the LLM raises an exception, the run falls back to the deterministic planner, and the switch is logged in `steps`.
  - A1 offline produces a structured `UNAVAILABLE` error and the answer says data is unavailable.
  - An invalid camera produces `NOT_FOUND`, and the planner stops after the failed attempts instead of looping.
- **Grounding:** numbers in the final answer that are missing from the evidence are listed in `grounding.unsupported_numbers`, and the evidence-based summary is appended to the answer.
- **Observability:** one trace per request through E's `src/observability/tracing.py`. Each tool gets a span (`as_type="tool"`), and each LLM call gets a `generation`. `/api/v1/ask` then calls `src.evaluation.live.evaluate_live` and `flush()`. `steps` contains concise decision summaries only, not chain-of-thought.

## Sequence diagrams

### UC1 - "Which camera detected the most rice pests in the last 30 minutes?"
```mermaid
sequenceDiagram
  actor U as User / Web UI
  participant API as Lab 2 API (/api/v1/ask)
  participant O as Orchestrator (LLM or deterministic-test)
  participant M as Monitoring Agent
  participant A1 as Lab 1 API (live) / Replay fixtures
  participant LF as Langfuse (via tracing.py)
  U->>API: POST question, mode, camera/time
  API->>LF: start_trace(session, tags=[mode, provider])
  API->>O: run_agent()
  O->>M: tool_calls get_stream_status, aggregate_detections(since=-30m)
  M->>A1: GET /api/v1/streams, /api/v1/detections/aggregate
  A1-->>M: streams + by_stream counts
  M->>LF: tool spans (args, latency, ok)
  M-->>O: ToolMessages + findings (top=CAM02, CAM05 stale)
  O->>M: get_detection_history(CAM02, -30m, limit 10)
  M->>A1: GET /api/v1/detections?stream_id=CAM02
  A1-->>M: events
  M-->>O: observations
  O->>O: finalize + grounding check
  O-->>API: AgentResult (answer, tool_calls, trace_id)
  API->>LF: evaluate_live scores + flush
  API-->>U: answer, supporting table, trace ID, mode banner
```

### UC2 - "What might rice blast detections on CAM03 mean, and what should I inspect next?"
```mermaid
sequenceDiagram
  actor U as User / Web UI
  participant O as Orchestrator
  participant M as Monitoring Agent
  participant K as Knowledge & Risk Agent
  participant A1 as Lab 1 API / Replay
  participant KB as knowledge/*.md (BM25)
  participant LF as Langfuse
  U->>O: question (CAM03, rice blast)
  O->>M: aggregate_detections(camera_ids=[CAM03], -2h)
  M->>A1: GET aggregate
  A1-->>M: rice blast 19 boxes / 3 incidents, mean conf 0.47
  M-->>O: observations
  O->>K: search_pest_knowledge, assess_risk(CAM03, rice blast), get_weather
  K->>KB: BM25 query
  KB-->>K: excerpts + source URLs
  K->>K: build risk evidence from OBSERVED aggregate (rules)
  K-->>O: risk=moderate (capped by confidence), weather unavailable
  K->>LF: tool spans
  O-->>U: cautious interpretation, what to inspect, sources, disclaimer
```

### UC3 - "Generate a monitoring report for all five cameras and highlight missing or low-confidence evidence."
```mermaid
sequenceDiagram
  actor U as User / Web UI
  participant O as Orchestrator
  participant M as Monitoring Agent
  participant R as Report Agent
  participant A1 as Lab 1 API / Replay
  participant LF as Langfuse
  U->>O: report request
  O->>M: get_stream_status(all), aggregate_detections(all, -2h)
  M->>A1: GET /streams, /detections/aggregate
  A1-->>M: CAM05 offline/stale, CAM04 only low-confidence
  M-->>O: observations + findings
  O->>R: generate_report(focus=missing/low-confidence)
  R->>R: build report ONLY from collected evidence
  R->>LF: tool span
  R-->>O: structured_report (cameras, highlights, limitations)
  O-->>U: report + highlights (missing: CAM05, low conf: CAM03 and CAM04)
```

### Edge case - A1 offline (live mode)
```mermaid
sequenceDiagram
  actor U as User / Web UI
  participant O as Orchestrator
  participant M as Monitoring Agent
  participant A1 as Lab 1 API (127.0.0.1:8001, down)
  participant LF as Langfuse
  U->>O: question (mode=live)
  O->>M: aggregate_detections
  M->>A1: GET (5 s timeout)
  A1--xM: connection refused
  M-->>O: ToolResult ok=false, error.code=UNAVAILABLE
  M->>LF: tool span with error
  O-->>U: "A1 detection data is UNAVAILABLE" - no numbers fabricated
```

## Verification
- `nice -n 19 uv run pytest -q tests/test_agents_usecases.py tests/test_agents_fake_llm.py tests/test_contract_drift.py` → 10 passed. The fake-LLM tests use a scripted `BaseChatModel` test double to exercise `bind_tools` → routed specialists → ToolMessages, plus grounding failure, JSON repair with the budget cap, and LLM-error degradation.
- `uv run python scripts/ask.py --use-cases` → `reports/use_cases/replay_<timestamp>.json` (deterministic-test planner, SYNTHETIC replay data).
- A real LLM run has not happened yet: it needs a configured provider (`LLM_PROVIDER`, `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`).
