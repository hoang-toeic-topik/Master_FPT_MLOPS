"""Public entry point: run_agent(question, ...) -> AgentResult."""
from __future__ import annotations
import time, uuid
from typing import Literal
from pydantic import BaseModel
from langchain_core.messages import HumanMessage, SystemMessage
from src.tools.a1_client import HttpA1Client, ReplayA1Client
from .graph import build_graph, SYSTEM, MAX_TOOL_CALLS
from .llm import build_llm
from .tracing_adapter import start_trace


class AgentResult(BaseModel):
    answer: str
    structured_report: dict | None = None
    tool_calls: list[dict] = []
    sources: list[dict] = []
    steps: list[str] = []
    trace_id: str | None = None
    session_id: str | None = None
    mode: str
    data_label: str
    llm_provider: str
    llm_model: str
    iterations: int = 0
    latency_ms: int = 0
    grounding: dict | None = None
    error: str | None = None


def run_agent(question: str, *, camera_ids: list[str] | None = None, since: str | None = None, until: str | None = None,
              mode: Literal["replay", "live"] = "replay", session_id: str | None = None, client=None, llm="auto") -> AgentResult:
    t0 = time.time(); session_id = session_id or uuid.uuid4().hex[:12]
    if llm == "auto":
        llm, provider, model = build_llm()
    elif llm is None:
        provider, model = "deterministic-test", "rule-based-planner (NOT an LLM)"
    else:
        provider, model = "injected-test-model", type(llm).__name__
    client = client or (HttpA1Client() if mode == "live" else ReplayA1Client())
    label = "LIVE A1" if mode == "live" else "REPLAY (SYNTHETIC fixtures)"
    tracer = start_trace("agrivision-ask", session_id=session_id, tags=[mode, provider],
                         input={"question": question, "camera_ids": camera_ids, "since": since, "until": until},
                         metadata={"mode": mode, "llm_provider": provider, "llm_model": model})
    ctx = f"Context: mode={mode}; camera_ids={camera_ids or 'all'}; since={since or 'default'}; until={until or 'now'}."
    state = {"question": question, "camera_ids": camera_ids, "since": since, "until": until,
             "messages": [SystemMessage(SYSTEM), HumanMessage(f"{question}\n{ctx}")], "pending": [], "evidence": {},
             "tool_log": [], "steps": [f"mode={label}; planner={provider}"], "iterations": 0, "tool_calls_used": 0}
    err = None
    try:
        out = build_graph(client, llm, tracer).invoke(state, {"recursion_limit": 4 * MAX_TOOL_CALLS + 6})
    except Exception as e:
        out = {**state, "answer": f"Agent failed safely: {type(e).__name__}: {e}"[:400]}; err = f"{type(e).__name__}: {e}"[:400]
    res = AgentResult(answer=out.get("answer", ""), structured_report=out.get("report"), tool_calls=out.get("tool_log", []),
                      sources=out.get("sources", []), steps=out.get("steps", []), trace_id=getattr(tracer, "trace_id", None),
                      session_id=session_id, mode=mode, data_label=label, llm_provider=provider, llm_model=model,
                      iterations=out.get("iterations", 0), latency_ms=int((time.time() - t0) * 1000),
                      grounding=out.get("grounding"), error=err)
    try: tracer.end(output={"answer": res.answer[:2000], "tool_calls": len(res.tool_calls), "error": err})
    except Exception: pass
    return res
