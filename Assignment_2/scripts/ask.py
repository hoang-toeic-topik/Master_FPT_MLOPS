"""CLI: uv run python scripts/ask.py "question" [--camera CAM03] [--since -30m] [--mode replay|live]
       uv run python scripts/ask.py --use-cases   (runs 3 use cases + edge cases, saves reports/use_cases/<mode>_<ts>.json)"""
import argparse, json, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
try:
    from dotenv import load_dotenv; load_dotenv()
except Exception: pass
from src.agents.runner import run_agent

CASES = [
    ("UC1_most_pests_30m", "Which camera detected the most rice pests in the last 30 minutes? Show the supporting data.", {}),
    ("UC2_rice_blast_CAM03", "What might rice blast detections on CAM03 mean, and what should I inspect next?", {}),
    ("UC3_report_all", "Generate a monitoring report for all five cameras and highlight missing or low-confidence evidence.", {}),
    ("EDGE_no_detections", "How many rice pests were detected on CAM05 in the last 30 minutes?", {}),
    ("EDGE_stale", "Is CAM05 fresh, and what is its status?", {"camera_ids": ["CAM05"]}),
    ("EDGE_invalid_camera", "Show detections for CAM09 in the last 30 minutes.", {}),
    ("EDGE_low_confidence", "What is the risk from rice bug detections on CAM04?", {}),
]

def main():
    p = argparse.ArgumentParser(); p.add_argument("question", nargs="?"); p.add_argument("--camera", action="append")
    p.add_argument("--since"); p.add_argument("--until"); p.add_argument("--mode", default=os.getenv("A2_MODE", "replay"))
    p.add_argument("--use-cases", action="store_true"); p.add_argument("--json", action="store_true")
    a = p.parse_args()
    if a.use_cases:
        out = []
        for cid, q, kw in CASES:
            r = run_agent(q, mode=a.mode, **kw); out.append({"case": cid, "question": q, "kwargs": kw, "result": r.model_dump()})
            print(f"== {cid} [{r.data_label} | planner={r.llm_provider}] tools={[t['tool'] + ('' if t['ok'] else '!') for t in r.tool_calls]}\n{r.answer}\n")
        d = ROOT / "reports" / "use_cases"; d.mkdir(parents=True, exist_ok=True)
        f = d / f"{a.mode}_{time.strftime('%Y%m%dT%H%M%S')}.json"; f.write_text(json.dumps(out, indent=2, default=str)); print("saved", f)
        return
    r = run_agent(a.question or "Give a status overview of all cameras.", camera_ids=a.camera, since=a.since, until=a.until, mode=a.mode)
    if a.json: print(r.model_dump_json(indent=2)); return
    print(f"[{r.data_label}] planner={r.llm_provider} model={r.llm_model} trace={r.trace_id}\n\n{r.answer}\n")
    for t in r.tool_calls: print(f"  {t['agent']:>14} {t['tool']:<22} ok={t['ok']} {t['latency_ms']}ms {t['result_summary']}")
    for s in r.sources: print("  source:", s["title"], s["url"])

if __name__ == "__main__":
    main()
