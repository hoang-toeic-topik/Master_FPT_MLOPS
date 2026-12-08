# Assignment 2 — Demo script (~8 minutes)

Rule: the UI shows `live A1`, `replay` or `mock`; say it aloud. Deterministic test mode is not an LLM ReAct run.

## 0. Before the session
```bash
cd /home/hello/project/master/MLOPS/Assignment_2
make setup && make test
cp .env.example .env   # add approved LLM / Langfuse keys locally (never commit)
```

## 1. Main flow (live A1)
1. Start A1 (`cd ../Assignment_1 && make demo`, or `make demo-mock` — then all detections are MOCK).
2. `make health` (A1 + A2), then `make demo` → open http://127.0.0.1:8002/.
3. Use case 1: "Which camera detected the most rice pests in the last 30 minutes? Show the supporting data." → show tool-call summary (`aggregate_detections`, `get_detection_history`), counts, trace ID.
4. Use case 2: "What might rice blast detections on CAM03 mean, and what should I inspect next?" → knowledge sources with URLs, cautious risk indicators.
5. Use case 3: "Generate a monitoring report for all five cameras and highlight missing or low-confidence evidence."
6. Edge cases: invalid camera ID (`CAM09`), A1 stopped (`make -C ../Assignment_1 stop`) → explicit "A1 unavailable", no invented data.
7. Langfuse (only if keys configured): open the trace by ID, show spans and evaluation scores; dashboard view.
8. `make evaluate` → `reports/eval/` per-case results.

## 2. Fallback — clearly REPLAY
`make demo-replay` uses `fixtures/events/` (labelled synthetic/recorded fixtures with known expected answers). State that
results are replay, not live A1 detections. If no LLM is configured, the deterministic test mode is used and must be named.

## 3. Shutdown
`make stop`.
