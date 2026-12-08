import hashlib
from pathlib import Path
import httpx
from src.agents.runner import run_agent
from src.tools.a1_client import HttpA1Client, ReplayA1Client
from src.tools import tools as T
ROOT = Path(__file__).resolve().parents[1]


def test_replay_aggregate_matches_expected():
    d = T.aggregate_detections({"since": "-30m"}, ReplayA1Client()).data
    assert d["ranking_by_pest_boxes"][0] == {"camera_id": "CAM02", "pest_boxes": 54, "pest_frames": 22, "pest_incidents": 2}
    assert d["per_camera"]["CAM01"]["pest_incidents"] == 3 and d["per_camera"]["CAM05"]["frames_inferred"] == 0
    b = T.aggregate_detections({"camera_ids": ["CAM03"], "since": "-2h"}, ReplayA1Client()).data
    assert b["per_camera"]["CAM03"]["by_class"]["rice blast"]["boxes"] == 19


def test_uc1_uc2_uc3_deterministic():
    r = run_agent("Which camera detected the most rice pests in the last 30 minutes? Show the supporting data.", llm=None)
    assert r.llm_provider == "deterministic-test" and "CAM02 with 54 boxes" in r.answer and r.grounding["grounded"]
    r = run_agent("What might rice blast detections on CAM03 mean, and what should I inspect next?", llm=None)
    assert "MODERATE" in r.answer and r.sources and {t["tool"] for t in r.tool_calls} >= {"search_pest_knowledge", "assess_risk"}
    r = run_agent("Generate a monitoring report for all five cameras and highlight missing or low-confidence evidence.", llm=None)
    assert r.structured_report["highlights"]["missing_evidence"] == ["CAM05"]


def test_invalid_camera_and_budget():
    r = run_agent("Show detections for CAM09 in the last 30 minutes.", llm=None)
    assert "CAM09" in r.answer and len(r.tool_calls) <= 6 and all(not t["ok"] for t in r.tool_calls)


def test_a1_offline_live():
    def boom(req): raise httpx.ConnectError("refused")
    c = HttpA1Client(transport=httpx.MockTransport(boom))
    r = run_agent("Which camera detected the most rice pests in the last 30 minutes?", mode="live", client=c, llm=None)
    assert "UNAVAILABLE" in r.answer and r.error is None


def test_fixtures_validate_schema():
    import json, jsonschema
    schema = json.loads((ROOT / "contracts/detection_event.schema.json").read_text())
    for f in (ROOT / "fixtures/events").glob("CAM*.jsonl"):
        jsonschema.validate(json.loads(f.read_text().splitlines()[0]), schema)
