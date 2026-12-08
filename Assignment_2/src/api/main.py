"""A2 FastAPI app (bind 127.0.0.1:8002 by default)."""
from __future__ import annotations
import os
from pathlib import Path
from typing import Literal
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from src.agents.runner import run_agent
from src.agents.llm import build_llm, llm_config
from src.tools.a1_client import HttpA1Client, ReplayA1Client
from src.tools import tools as T

DEFAULT_MODE = os.getenv("A2_MODE", "replay")
WEB = Path(__file__).resolve().parents[2] / "web"
app = FastAPI(title="AgriVision A2 agent API", version="0.1.0")


class AskBody(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    camera_ids: list[str] | None = None
    since: str | None = None
    until: str | None = None
    mode: Literal["replay", "live"] | None = None
    session_id: str | None = None


def _client(mode):
    return HttpA1Client() if mode == "live" else ReplayA1Client()


@app.get("/health")
def health():
    _, prov, model = build_llm()
    a1 = None
    if DEFAULT_MODE == "live":
        try: a1 = HttpA1Client().health()
        except Exception as e: a1 = {"status": "unavailable", "error": str(e)[:200]}
    return {"status": "ok", "mode": DEFAULT_MODE, "data_label": "LIVE A1" if DEFAULT_MODE == "live" else "REPLAY (SYNTHETIC fixtures)",
            "llm_provider": prov, "llm_model": model, "llm_configured_provider": llm_config()["provider"], "a1": a1}


@app.post("/api/v1/ask")
def ask(b: AskBody):
    mode = b.mode or DEFAULT_MODE
    res = run_agent(b.question, camera_ids=b.camera_ids, since=b.since, until=b.until, mode=mode, session_id=b.session_id)
    out = res.model_dump()
    try:
        from src.evaluation.live import evaluate_live
        out["scores"] = evaluate_live(res)
    except Exception as e:
        out["scores_error"] = f"{type(e).__name__}: {e}"[:200]
    try:
        from src.observability.tracing import get_tracer
        get_tracer().flush()
    except Exception:
        pass
    return out


@app.get("/api/v1/context")
def context(mode: Literal["replay", "live"] | None = None, since: str = "-30m"):
    mode = mode or DEFAULT_MODE
    c = _client(mode) if mode == "replay" else HttpA1Client(timeout=3)
    st = T.get_stream_status({}, c)
    ag = T.aggregate_detections({"since": since}, c)
    return {"mode": mode, "status": st.model_dump(), "aggregate": ag.model_dump()}


if WEB.exists():
    app.mount("/static", StaticFiles(directory=WEB), name="static")

    @app.get("/")
    def index():
        return FileResponse(WEB / "index.html")
