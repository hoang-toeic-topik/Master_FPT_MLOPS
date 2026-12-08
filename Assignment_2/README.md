# AgriVision AI — Assignment 2: ReAct Agricultural Monitoring Agents with Langfuse

Status: work in progress. Live rubric status: `docs/REQUIREMENTS.md`. Nothing here is a measured result unless it links an evidence file.

## Overview
Turns raw frame-level detections from Assignment 1 into evidence-grounded monitoring insights. A bounded ReAct
workflow (LangGraph) with an Orchestrator and specialist agents (Monitoring, Knowledge & Risk, Report) calls typed,
read-only tools against the A1 HTTP API (or replay fixtures) and a curated, cited rice pest/disease knowledge base.
Langfuse records traces and live evaluation scores when credentials are configured.

## Modes (always shown in UI/API responses)
| Mode | Data | LLM |
|---|---|---|
| `live A1` | A1 API at `A1_BASE_URL` (default `http://127.0.0.1:8001`) | configured LLM provider (env), if approved |
| `replay` | `fixtures/events/` (synthetic/recorded, labelled) | same, or deterministic test mode |
| `mock` / deterministic test | fixtures | rule-based deterministic planner — **not** an LLM ReAct run |

## Architecture (summary)
`UI/API → Orchestrator (ReAct loop, max iterations, tool timeouts) → specialist agents → tools
(get_stream_status, get_detection_history, aggregate_detections, search_pest_knowledge, assess_risk,
generate_report, optional get_weather) → A1 API / knowledge base`, all spans traced to Langfuse.
Details: `docs/ARCHITECTURE.md`; sequence diagrams: `docs/components/agents.md`.

## Environments
| Host | Evidence |
|---|---|
| Ubuntu laptop: i7-11800H, 15 GB RAM, RTX 3050 4 GB (reserved for A1; A2 does not use the GPU), Python 3.12.3, uv 0.12 | `../Assignment_1/reports/env/env_devlaptop_*.txt` |

## Installation and commands
```bash
cd Assignment_2
make setup          # uv sync, .env from .env.example
make test           # log -> reports/tests/pytest_<timestamp>.txt
make demo-replay    # no A1 required (REPLAY label)
make demo           # live A1 (start A1 first)
make evaluate       # labelled eval cases -> reports/eval/
make health | make logs | make stop
```
LLM/Langfuse settings: see `.env.example` (Agent E). No credentials are configured by default → deterministic test mode.

## Ports
| Service | Default | Env var |
|---|---|---|
| A2 API (+ UI) | 8002 | `A2_API_PORT` |
| A2 dashboard (dev) | 3002 | `A2_WEB_PORT` |
| A1 API (consumed) | 8001 | `A1_BASE_URL` |
| Langfuse (if self-hosted) | 3003 | `LANGFUSE_HOST` |

## Sources and licences
- Detections come from Assignment 1 (model trained on Roboflow Universe "rice-disease-and-pest" by label-knoos, CC BY 4.0; no peer-reviewed paper verified).
- Knowledge notes in `knowledge/` are brief original summaries with source URL and access date (e.g. IRRI Rice Knowledge Bank); no pesticide dosages are prescribed.
- Software: LangGraph/LangChain (MIT), Langfuse SDK (MIT), FastAPI (MIT).

## AI assistance disclosure
Built with substantial assistance from **Claude Code** (Anthropic). Results are reported only with evidence files.

## Limitations
- Answers are only as good as A1 detections (small dataset, domain shift, false positives/negatives).
- Frame-level box counts ≠ unique pests; incidents use temporal gap merging and are not verified counts.
- LLM tool-calling reliability depends on the configured provider; bounded loop + validation + deterministic fallback mitigate but do not remove this. No LLM run is claimed until measured.
- Risk assessments are rule-based indicators, not diagnoses; recommendations require agronomist confirmation.
- Langfuse dashboard/trace evidence is BLOCKED until credentials are provided.
