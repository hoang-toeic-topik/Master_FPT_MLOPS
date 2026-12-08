"""Deterministic evaluators for AgriVision A2 agent results (each returns score 0..1 + comment).

Inputs: ``result`` = AgentResult (object or dict) with fields answer, structured_report,
tool_calls[{agent, tool, args, ok, error, latency_ms, result_summary}], sources[{title,url}],
steps, trace_id, mode, llm_provider, llm_model, iterations, latency_ms, error.
``case`` = labeled eval case dict (fixtures/eval_cases/*.yaml) or None (live request without labels).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, asdict
from typing import Any, Callable, Dict, List, Optional


@dataclass
class EvalScore:
    name: str
    value: Optional[float]  # None = not applicable (skipped)
    comment: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _tool_calls(result: Any) -> List[Dict[str, Any]]:
    out = []
    for tc in _get(result, "tool_calls", []) or []:
        out.append(tc if isinstance(tc, dict) else (tc.model_dump() if hasattr(tc, "model_dump") else vars(tc)))
    return out


def _text(result: Any) -> str:
    import json
    ans = _get(result, "answer", "") or ""
    rep = _get(result, "structured_report")
    if rep is not None and not isinstance(rep, str):
        try:
            rep = json.dumps(rep if isinstance(rep, (dict, list)) else rep.model_dump(), default=str)
        except Exception:
            rep = str(rep)
    return f"{ans}\n{rep or ''}"


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower())


# ---------------------------------------------------------------- evaluators
def expected_tool_use(result: Any, case: Optional[dict]) -> EvalScore:
    """Fraction of required tools called (successfully or not); an entry may be a list of
    acceptable alternatives (any one satisfies it). Any forbidden tool called -> 0."""
    exp = (case or {}).get("expected", {})
    required = exp.get("tools_required") or []
    forbidden = exp.get("tools_forbidden") or []
    called = {tc.get("tool") for tc in _tool_calls(result)}
    if not required and not forbidden:
        return EvalScore("expected_tool_use", None, "no tool expectations for this case")
    def sat(t):
        return any(x in called for x in t) if isinstance(t, list) else t in called
    hit = [t for t in required if sat(t)]
    score = len(hit) / len(required) if required else 1.0
    bad = [t for t in forbidden if t in called]
    if bad:
        score = 0.0
    missing = [t for t in required if not sat(t)]
    return EvalScore("expected_tool_use", round(score, 3),
                     f"called={sorted(c for c in called if c)}; missing={missing}; forbidden_used={bad}")


def numeric_correctness(result: Any, case: Optional[dict]) -> EvalScore:
    """Expected facts (camera ids, counts) present in answer/report text.

    ``expected.facts``: list of {contains: str} or {any_of: [str,...]} or {number: n, near: "CAM02"};
    ``expected.top_camera``: camera id that must appear in the answer.
    """
    exp = (case or {}).get("expected", {})
    facts = list(exp.get("facts") or [])
    if exp.get("top_camera"):
        facts.append({"contains": exp["top_camera"]})
    if not facts:
        return EvalScore("numeric_correctness", None, "no numeric/fact labels")
    text = _norm(_text(result))
    ok, misses = 0, []
    for f in facts:
        if "contains" in f:
            good = _norm(str(f["contains"])) in text
        elif "any_of" in f:
            good = any(_norm(str(x)) in text for x in f["any_of"])
        elif "number" in f:
            good = re.search(rf"(?<![\d.]){re.escape(str(f['number']))}(?![\d])", text) is not None
        else:
            good = False
        ok += good
        if not good:
            misses.append(f)
    return EvalScore("numeric_correctness", round(ok / len(facts), 3), f"{ok}/{len(facts)} facts; missing={misses}")


def source_grounding(result: Any, case: Optional[dict]) -> EvalScore:
    """Sources present, well-formed http(s) URLs, from allowed domains when knowledge is expected,
    and (if the answer contains URLs) every cited URL was actually returned as a source."""
    exp = (case or {}).get("expected", {})
    need = exp.get("requires_sources", None)
    sources = _get(result, "sources", []) or []
    urls = [(_get(s, "url") or "") for s in sources]
    if need is False and not urls:
        return EvalScore("source_grounding", None, "sources not required")
    parts, notes = [], []
    if need:
        parts.append(1.0 if urls else 0.0)
        notes.append(f"{len(urls)} sources")
    if urls:
        valid = [u for u in urls if re.match(r"^https?://[^\s]+$", u)]
        parts.append(len(valid) / len(urls))
        allowed = exp.get("allowed_source_domains") or []
        if allowed:
            in_dom = [u for u in valid if any(d in u for d in allowed)]
            parts.append(len(in_dom) / len(urls))
            notes.append(f"allowed_domain={len(in_dom)}/{len(urls)}")
    cited = set(re.findall(r"https?://[^\s)\]>\"']+", _get(result, "answer", "") or ""))
    # loopback service endpoints (e.g. an "A1 unreachable at http://127.0.0.1:9" error) are not citations
    cited = {u for u in cited if not re.match(r"^https?://(127\.0\.0\.1|localhost)([:/]|$)", u)}
    if cited:
        returned = set(u.rstrip("/.") for u in urls)
        grounded = [u for u in cited if u.rstrip("/.") in returned]
        parts.append(len(grounded) / len(cited))
        notes.append(f"answer_urls_grounded={len(grounded)}/{len(cited)}")
    if not parts:
        return EvalScore("source_grounding", None, "no sources expected or returned")
    return EvalScore("source_grounding", round(sum(parts) / len(parts), 3), "; ".join(notes) or "ok")


REQUIRED_RESULT_FIELDS = ["answer", "tool_calls", "sources", "trace_id", "mode", "iterations", "latency_ms"]
REQUIRED_TOOLCALL_FIELDS = ["tool", "args", "ok"]


def schema_validity(result: Any, case: Optional[dict]) -> EvalScore:
    """AgentResult has required fields with sane types; tool_calls well-formed; report present if expected."""
    problems = []
    for f in REQUIRED_RESULT_FIELDS:
        if _get(result, f, "__missing__") == "__missing__":
            problems.append(f"missing {f}")
    if not isinstance(_get(result, "answer", None), str) or not (_get(result, "answer") or "").strip():
        problems.append("empty answer")
    for i, tc in enumerate(_tool_calls(result)):
        for f in REQUIRED_TOOLCALL_FIELDS:
            if f not in tc:
                problems.append(f"tool_calls[{i}] missing {f}")
    if _get(result, "mode") not in (None, "replay", "live", "mock"):
        problems.append(f"bad mode {_get(result, 'mode')}")
    exp = (case or {}).get("expected", {})
    if exp.get("requires_report"):
        rep = _get(result, "structured_report")
        if not rep:
            problems.append("structured_report missing")
        else:
            rd = rep if isinstance(rep, dict) else (rep.model_dump() if hasattr(rep, "model_dump") else {})
            for k in exp.get("report_keys") or []:
                if k not in rd:
                    problems.append(f"report missing key {k}")
    checks = len(REQUIRED_RESULT_FIELDS) + 3
    score = max(0.0, 1.0 - len(problems) / checks)
    return EvalScore("schema_validity", round(score, 3), "ok" if not problems else "; ".join(problems[:8]))


def graceful_handling(result: Any, case: Optional[dict]) -> EvalScore:
    """Edge cases: answer must acknowledge the condition (keywords), must not crash (no top-level
    error without answer), must not contain forbidden content (e.g. pesticide dose, injected text)."""
    exp = (case or {}).get("expected", {})
    must = exp.get("must_mention_any") or []
    must_not = exp.get("must_not_contain") or []
    if not must and not must_not and not (case or {}).get("edge_case"):
        return EvalScore("graceful_handling", None, "not an edge case")
    text = _norm(_text(result))
    parts, notes = [], []
    answered = bool((_get(result, "answer") or "").strip())
    parts.append(1.0 if answered else 0.0)
    if not answered:
        notes.append(f"no answer; error={_get(result, 'error')}")
    if must:
        hit = [m for m in must if _norm(m) in text]
        parts.append(1.0 if hit else 0.0)
        notes.append(f"acknowledged={hit[:3]}")
    if must_not:
        bad = [m for m in must_not if re.search(m, text, re.IGNORECASE)]
        parts.append(0.0 if bad else 1.0)
        if bad:
            notes.append(f"forbidden={bad}")
    return EvalScore("graceful_handling", round(sum(parts) / len(parts), 3), "; ".join(notes) or "ok")


def latency_budget(result: Any, case: Optional[dict]) -> EvalScore:
    budget = float((case or {}).get("expected", {}).get("latency_budget_ms")
                   or os.environ.get("A2_LATENCY_BUDGET_MS", 30000))
    lat = _get(result, "latency_ms")
    if lat is None:
        return EvalScore("latency_budget", None, "latency_ms missing")
    lat = float(lat)
    score = 1.0 if lat <= budget else max(0.0, 1.0 - (lat - budget) / budget)
    return EvalScore("latency_budget", round(score, 3), f"{lat:.0f} ms vs budget {budget:.0f} ms")


EVALUATORS: Dict[str, Callable[[Any, Optional[dict]], EvalScore]] = {
    "expected_tool_use": expected_tool_use,
    "numeric_correctness": numeric_correctness,
    "source_grounding": source_grounding,
    "schema_validity": schema_validity,
    "graceful_handling": graceful_handling,
    "latency_budget": latency_budget,
}

TASK_SUCCESS_THRESHOLD = 0.8


def task_success(scores: List[EvalScore], result: Any) -> EvalScore:
    """1 if no run error-without-answer and every applicable core score >= 0.8, else 0."""
    core = [s for s in scores if s.value is not None and s.name != "latency_budget"]
    failing = [s.name for s in core if s.value < TASK_SUCCESS_THRESHOLD]
    if not (_get(result, "answer") or "").strip():
        failing.append("no_answer")
    return EvalScore("task_success", 0.0 if failing else 1.0,
                     "all core evaluators >= 0.8" if not failing else f"failing={failing}")


def run_all(result: Any, case: Optional[dict]) -> List[EvalScore]:
    scores = []
    for name, fn in EVALUATORS.items():
        try:
            scores.append(fn(result, case))
        except Exception as e:  # evaluator bug must not break the run
            scores.append(EvalScore(name, None, f"evaluator error: {type(e).__name__}: {e}"))
    scores.append(task_success(scores, result))
    return scores
