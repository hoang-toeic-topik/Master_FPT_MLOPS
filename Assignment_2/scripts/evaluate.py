#!/usr/bin/env python
"""Batch evaluation of the AgriVision A2 agent over labeled cases.

  uv run python scripts/evaluate.py --mode replay --out reports/evaluation/
  uv run python scripts/evaluate.py --mode live   --out reports/evaluation/   # needs A1 running

Writes: <out>/<mode>_results.json (raw per-case results + scores), <out>/<mode>_scores.csv,
<out>/<mode>_summary.json (means, pass rate, sample counts), <out>/evaluators.md (definitions).
Scores are also attached to each run's Langfuse trace when Langfuse keys are configured.
"""
import argparse, csv, json, os, sys, time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

import yaml  # noqa: E402
from evaluation.evaluators import EVALUATORS, TASK_SUCCESS_THRESHOLD  # noqa: E402
from evaluation.live import evaluate_live  # noqa: E402
from evaluation import llm_judge  # noqa: E402
from observability.tracing import get_tracer  # noqa: E402


def to_dict(r):
    if isinstance(r, dict):
        return r
    if hasattr(r, "model_dump"):
        return r.model_dump(mode="json")
    if hasattr(r, "__dataclass_fields__"):
        from dataclasses import asdict
        return asdict(r)
    return dict(vars(r))


def write_definitions(out: Path):
    lines = ["# AgriVision A2 evaluator definitions", "",
             "All deterministic evaluators return a score in [0,1] plus a comment; `null` = not applicable "
             "(skipped, excluded from means and not sent to Langfuse). Scores are sent to Langfuse as "
             "`eval.<name>` NUMERIC scores on the request trace (application-side live evaluation).", ""]
    for name, fn in EVALUATORS.items():
        lines += [f"## {name}", "", (fn.__doc__ or "").strip(), ""]
    lines += ["## task_success", "", f"1 if the agent produced an answer and every applicable core evaluator "
              f"(all except latency_budget) is >= {TASK_SUCCESS_THRESHOLD}; else 0.", "",
              "## llm_judge_groundedness (optional, disabled by default)", "", "```", llm_judge.__doc__.strip(), "```", ""]
    (out / "evaluators.md").write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["replay", "live"], default="replay")
    ap.add_argument("--out", default=str(ROOT / "reports" / "evaluation"))
    ap.add_argument("--cases", default=str(ROOT / "fixtures" / "eval_cases" / "cases.yaml"))
    ap.add_argument("--only", nargs="*", help="case ids")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    write_definitions(out)
    cases = [c for c in yaml.safe_load(open(a.cases))["cases"] if c["suite"] == a.mode]
    if a.only:
        cases = [c for c in cases if c["id"] in a.only]
    try:
        from agents.runner import run_agent
    except Exception as e:
        print(f"BLOCKED: cannot import agents.runner.run_agent ({type(e).__name__}: {e})")
        return 3
    tracer = get_tracer()
    rows, raw = [], []
    for c in cases:
        t0 = time.perf_counter()
        # a case may pin A1_BASE_URL (e.g. L03 points at a closed port to test A1-down handling)
        prev_url = os.environ.get("A1_BASE_URL")
        if c.get("a1_base_url"):
            os.environ["A1_BASE_URL"] = c["a1_base_url"]
        try:
            res = run_agent(c["question"], camera_ids=c.get("camera_ids"), since=c.get("since"),
                            until=c.get("until"), mode=a.mode, session_id=f"eval-{a.mode}")
            rd = to_dict(res)
        except Exception as e:  # runner crash is itself a result
            rd = {"answer": "", "error": f"{type(e).__name__}: {e}", "tool_calls": [], "sources": [],
                  "trace_id": None, "mode": a.mode, "latency_ms": (time.perf_counter() - t0) * 1000}
        finally:
            if c.get("a1_base_url"):
                if prev_url is None: os.environ.pop("A1_BASE_URL", None)
                else: os.environ["A1_BASE_URL"] = prev_url
        scores = evaluate_live(rd, c, tracer=tracer)
        raw.append({"case_id": c["id"], "question": c["question"], "expected": c.get("expected"),
                    "result": rd, "scores": scores})
        row = {"case_id": c["id"], "trace_id": rd.get("trace_id"), "llm_provider": rd.get("llm_provider"),
               "latency_ms": rd.get("latency_ms"), "error": rd.get("error")}
        row.update({s["name"]: s["value"] for s in scores})
        rows.append(row)
        print(f"{c['id']:<34} task_success={row.get('task_success')} latency_ms={row.get('latency_ms')}")
    tracer.flush()
    names = list(EVALUATORS) + ["task_success"]
    summary = {"generated_at": datetime.now(timezone.utc).isoformat(), "mode": a.mode,
               "n_cases": len(rows), "tracing_backend": tracer.backend,
               "llm_providers": sorted({str(r.get("llm_provider")) for r in rows}), "metrics": {}}
    for n in names:
        vals = [r[n] for r in rows if r.get(n) is not None]
        summary["metrics"][n] = {"n_applicable": len(vals), "mean": round(sum(vals) / len(vals), 4) if vals else None}
    json.dump(raw, open(out / f"{a.mode}_results.json", "w"), indent=2, default=str)
    json.dump(summary, open(out / f"{a.mode}_summary.json", "w"), indent=2)
    with open(out / f"{a.mode}_scores.csv", "w", newline="") as f:
        cols = ["case_id", "trace_id", "llm_provider", "latency_ms", "error"] + names
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
