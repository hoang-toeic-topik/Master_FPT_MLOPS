"""Application-side live evaluation: score a real agent request and attach scores to its Langfuse trace.

Used INSTEAD of native Langfuse online evaluators (LLM-as-judge evaluators configured in the
Langfuse UI need a paid/LLM-connected setup); scores are sent via ``Langfuse.create_score(trace_id=...)``
through :class:`observability.tracing.Tracer`. Without Langfuse keys the scores go to the local
JSONL log only (reports/runtime/traces.jsonl).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from .evaluators import EvalScore, _get, run_all
from .llm_judge import judge_enabled, llm_judge


def evaluate_live(result: Any, case: Optional[dict] = None, tracer: Any = None,
                  send: bool = True, use_llm_judge: Optional[bool] = None) -> List[Dict[str, Any]]:
    """Compute deterministic (+ optional judge) scores and attach them to ``result.trace_id``.

    Never raises. Returns list of {name, value, comment}. Skipped (not applicable) scores are
    returned with value None and are NOT sent.
    """
    try:
        scores: List[EvalScore] = run_all(result, case)
        if use_llm_judge or (use_llm_judge is None and judge_enabled()):
            scores.append(llm_judge(result, case))
    except Exception as e:
        return [{"name": "evaluation_error", "value": None, "comment": str(e)}]
    trace_id = _get(result, "trace_id")
    if send and trace_id:
        try:
            if tracer is None:
                try:
                    from observability.tracing import get_tracer
                except ImportError:
                    from src.observability.tracing import get_tracer
                tracer = get_tracer()
            for s in scores:
                if s.value is not None:
                    tracer.score_trace(trace_id, f"eval.{s.name}", s.value, comment=s.comment,
                                       data_type="NUMERIC")
        except Exception:
            pass
    return [s.to_dict() for s in scores]
