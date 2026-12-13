# Assignment 2 — AI agent for rice field monitoring

Assignment 1 produces thousands of detection boxes. This agent turns them into answers: which camera saw the most pests,
what a detection might mean, what to inspect next. It gets its numbers from tools, cites its sources, and says when the
evidence is weak.

## How it works

```
Question → Orchestrator (Gemini): think → call a tool → read the result → repeat, at most 6 tool calls
             ├─ Monitoring agent:       camera status, detection history, totals        → Assignment 1 API
             ├─ Knowledge & Risk agent: rice pest notes with sources, risk rules, weather
             └─ Report agent:           report built only from the collected results
         → number check → answer with sources        (every step is traced in Langfuse)
```

After the answer is written, a check compares every number in it with the tool results. If a number is missing there, the UI
shows a warning and adds a summary built directly from the data.

Diagrams: [`../so_do_flow.md`](../so_do_flow.md), [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). Agents, tools and sequence diagrams:
[`docs/components/agents.md`](docs/components/agents.md).

## Run

The easiest way is [`./start_all.sh`](../README.md#run-everything) in the repository root; it starts Assignment 1, this agent and
Langfuse. The UI is at http://127.0.0.1:8002 and has a button for each of the three use cases.

To run this assignment alone:

| Command | What it does |
|---|---|
| `make setup` | Python env, `.env` from `.env.example` |
| `make demo-replay` | demo on synthetic example data, Assignment 1 not needed (labelled REPLAY) |
| `make demo` | demo on live detections; start Assignment 1 first |
| `make test` | tests, log saved in `reports/tests/` |
| `make evaluate` | labelled evaluation cases, results in `reports/evaluation/` |
| `make check-langfuse` | check the Langfuse connection without printing keys |
| `make health`, `make logs`, `make stop` | check, read logs, stop |

## LLM

Set these in `.env`, which is git-ignored:

| `LLM_PROVIDER` | Key | Default model |
|---|---|---|
| `gemini` (used in the demo) | `GEMINI_API_KEY` | `gemini-3.8-flash` |
| `anthropic` | `LLM_API_KEY` or `ANTHROPIC_API_KEY` | set `LLM_MODEL` |
| `openai_compatible`, e.g. Ollama | `LLM_BASE_URL`, `LLM_API_KEY` | `qwen2.5:1.5b` |
| empty | – | rule-based planner, **not** an LLM |

If the key is missing or a call fails, the agent falls back to the rule-based planner. The UI and the API always show which
planner and which data (live, replay or mock) produced an answer.

## Langfuse

Langfuse runs on this machine in Docker:

```bash
scripts/langfuse.sh up        # also: down, status, logs
```

The first start creates the login and the API keys and connects the agent to them. Open http://127.0.0.1:3003 and sign in with
`LANGFUSE_INIT_USER_EMAIL` and `LANGFUSE_INIT_USER_PASSWORD` from `infra/langfuse/.env` (git-ignored). Each question is one trace
with the time and tokens of every LLM and tool call, plus `eval.*` scores. Without Langfuse the same data still goes to
`reports/runtime/traces.jsonl`. More: [`infra/langfuse/README.md`](infra/langfuse/README.md).

## Ports

| Service | Port | Variable |
|---|---|---|
| Agent UI and API | 8002 | `A2_API_PORT` |
| Assignment 1 API | 8001 | `A1_BASE_URL` |
| Langfuse | 3003 | `LANGFUSE_HOST` |

## Evidence

- Demo video with Gemini on live detections: `reports/demo/agrivision_demo_a2_gemini.mp4`
- Langfuse screenshots: `reports/langfuse/`
- Live evaluation with Gemini, 3 of 3 cases passed (2026-12-08): `reports/evaluation/live_gemini_summary_20261208_195113.json`
- Recorded use cases: `reports/use_cases/live_gemini_latest.json`

## Limitations

- Answers are only as good as the Assignment 1 detections, which include false ones.
- Boxes are not insects: the same pest is counted in every frame. An "incident" groups nearby frames and is not a verified count either.
- The live evaluation has only three cases. Scores on the replay data mainly show that the system works, not how good the LLM is.
- The number check proves that a number exists in the tool results, not that the sentence around it is right.
- Risk levels come from simple rules and are not a diagnosis. The agent never gives pesticide doses; an agronomist must confirm.

## Sources and AI assistance

- Detections: model trained on ["rice-disease-and-pest"](https://universe.roboflow.com/label-knoos/rice-disease-and-pest) by label-knoos, CC BY 4.0.
- `knowledge/`: short original summaries with source links and access dates, for example from the IRRI Rice Knowledge Bank.
- Software: LangGraph and LangChain (MIT), Langfuse (MIT), FastAPI (MIT); web assets in [`web/THIRD_PARTY.md`](web/THIRD_PARTY.md).
- Built with substantial help from Claude Code (Anthropic).
