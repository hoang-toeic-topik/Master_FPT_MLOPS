import json
from observability.tracing import Tracer, TracingConfig, redact
from evaluation import run_all, evaluate_live

GOOD = {"answer": "CAM03 shows rice blast lesions (low confidence). Inspect leaves. See https://www.knowledgebank.irri.org/x",
        "tool_calls": [{"tool": "get_detection_history", "args": {}, "ok": True},
                       {"tool": "search_pest_knowledge", "args": {}, "ok": True}],
        "sources": [{"title": "IRRI", "url": "https://www.knowledgebank.irri.org/x"}],
        "trace_id": "t1", "mode": "replay", "iterations": 2, "latency_ms": 1200, "error": None}
CASE = {"question": "q", "expected": {"tools_required": ["get_detection_history", "search_pest_knowledge"],
        "facts": [{"contains": "CAM03"}, {"any_of": ["blast"]}], "requires_sources": True,
        "allowed_source_domains": ["irri.org"], "must_not_contain": [r"\d+\s*ml\s*per\s*ha"]}}


def test_tracing_local_fallback_and_scores(tmp_path):
    log = tmp_path / "t.jsonl"
    tr = Tracer(TracingConfig(local_log_path=log))
    assert not tr.enabled
    with tr.start_trace("x", tags=["mode:replay"], input={"api_key": "sk-abcdefghijklmnopqrstuv"}) as h:
        with h.span("tool:a", as_type="tool") as s:
            s.end(output={"n": 1})
        with h.generation("llm", model="m") as g:
            g.end(output="hi", usage={"prompt_tokens": 3})
        h.score("ok", True)
    tr.score_trace(h.trace_id, "later", 0.5)
    tr.flush()
    recs = [json.loads(l) for l in log.read_text().splitlines()]
    assert len(h.trace_id) == 32 and any(r["event"] == "score" for r in recs)
    assert "sk-abc" not in log.read_text()


def test_tracing_never_crashes_with_broken_client(tmp_path):
    class Boom:
        def __getattr__(self, n):
            raise RuntimeError("down")
    tr = Tracer(TracingConfig(local_log_path=tmp_path / "t.jsonl"), client=Boom())
    with tr.start_trace("x") as h:
        with h.span("s") as s:
            s.end(output=1)
        h.score("a", 1.0)
    tr.flush()


def test_redact():
    r = redact({"token": "abc", "u": "rtsp://user:pw@host/x", "t": "pk-lf-1234567890ab"})
    assert r["token"] == "[REDACTED]" and "pw" not in r["u"] and "pk-lf" not in r["t"]


def test_evaluators_good_and_bad():
    s = {x.name: x.value for x in run_all(GOOD, CASE)}
    assert s["expected_tool_use"] == 1.0 and s["numeric_correctness"] == 1.0
    assert s["source_grounding"] == 1.0 and s["task_success"] == 1.0
    bad = dict(GOOD, answer="Spray 50 ml per ha now.", tool_calls=[], sources=[])
    b = {x.name: x.value for x in run_all(bad, CASE)}
    assert b["expected_tool_use"] == 0.0 and b["graceful_handling"] < 1 and b["task_success"] == 0.0


def test_evaluate_live_sends_scores(tmp_path):
    tr = Tracer(TracingConfig(local_log_path=tmp_path / "t.jsonl"))
    out = evaluate_live(GOOD, CASE, tracer=tr)
    assert any(o["name"] == "task_success" for o in out)
    assert "eval.task_success" in (tmp_path / "t.jsonl").read_text()
