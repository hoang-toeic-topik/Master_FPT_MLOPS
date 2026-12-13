# Observability (Langfuse), owned by Agent E

- SDK: `langfuse==5.3.0` (OpenTelemetry-based). Facade: `src/observability/tracing.py`. The agent never imports langfuse directly.
- `get_tracer()` -> `Tracer`. `tracer.start_trace(name, session_id, user_id, tags, input, metadata)` -> `TraceHandle`
  (root observation `as_type="agent"` and `propagate_attributes(session_id, user_id, tags, trace_name, metadata)`).
  `handle.span(name, input, metadata, as_type="span|agent|tool|chain|retriever")` and `handle.generation(name, model, input)` are
  context managers yielding objects with `.end(output, metadata, usage, error)` / `.update(**kw)`.
  `handle.score(name, value, comment, data_type)` calls `Langfuse.create_score(trace_id=...)`. `handle.end(output, error)`. `handle.url`.
  `tracer.langchain_callback(handle)` returns `langfuse.langchain.CallbackHandler(trace_context={trace_id, parent_span_id})` or None.
  `tracer.score_trace(trace_id, ...)`, `tracer.flush()`.
- Recommended tags: `mode:replay|live`, `llm:<provider>`, `model:<name>`, `dataset:<fixture-set>`, `planner:deterministic|llm`.
- Self-hosted Langfuse v4: `scripts/langfuse.sh up|down|status|logs` (UI at http://127.0.0.1:3003, local only). The first `up` creates random
  secrets in `infra/langfuse/.env` and adds `LANGFUSE_*` to `.env`; both files are git-ignored. `down` keeps the traces.
- Evidence: `reports/langfuse/langfuse_dashboard.png`, `langfuse_trace.png`, `langfuse_scores.png`.
- LLM token counts are sent as `usage`, so Langfuse shows tokens per call.
- Without keys, Langfuse is never initialised. Every trace, observation and score is appended to `reports/runtime/traces.jsonl`
  (`A2_TRACE_LOG`, "off" disables it). With keys, the same data is also sent to Langfuse.
- Safety: all telemetry calls are wrapped, so failures log a warning and never raise. `redact()` masks secret-like keys, Langfuse/OpenAI-style
  keys, bearer tokens and credentials in URLs, and truncates long strings.
- Verify connectivity: `uv run python scripts/check_langfuse.py [--send-test-trace]`. It prints only whether keys are set (`*_set` booleans), never the keys.
- Hosting options: `infra/langfuse/README.md`. Screenshot guide: `scripts/langfuse_screenshot_guide.md`.
