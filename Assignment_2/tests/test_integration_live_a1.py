"""Cross-repo integration: A2 tools and agent in LIVE mode against a running Assignment_1 instance.

By default the fixture starts A1 with the deterministic MOCK detector on SYNTHETIC videos, so this proves the
HTTP contract/wiring only, not detection quality. Set A1_BASE_URL to test against an already running A1.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration
SCHEMA = json.loads((Path(__file__).resolve().parents[1] / "contracts" / "detection_event.schema.json").read_text())


@pytest.fixture()
def http_client(live_a1):
    from src.tools.a1_client import HttpA1Client
    return HttpA1Client(base_url=live_a1["base_url"], timeout=5)


def test_live_health_and_streams(http_client):
    assert http_client.health()["status"] == "ok"
    streams = http_client.list_streams()
    assert len(streams) >= 5


def test_live_detections_match_versioned_schema(http_client):
    import jsonschema
    items = http_client.get_detections(limit=200)
    items = items["items"] if isinstance(items, dict) else items
    assert items
    v = jsonschema.Draft202012Validator(SCHEMA)
    for ev in items:
        assert not list(v.iter_errors(ev))


def test_live_tools(http_client):
    from src.tools import tools as T
    st = T.get_stream_status({}, http_client)
    assert st.ok, st
    ag = T.aggregate_detections({"since": "-30m"}, http_client)
    assert ag.ok, ag
    bad = T.get_detection_history({"camera_id": "CAM09", "since": "-30m"}, http_client)
    assert not bad.ok


def test_live_agent_three_use_cases(http_client):
    from src.agents.runner import run_agent
    for q in ("Which camera detected the most rice pests in the last 30 minutes? Show the supporting data.",
              "What might rice blast detections on CAM03 mean, and what should I inspect next?",
              "Generate a monitoring report for all five cameras and highlight missing or low-confidence evidence."):
        r = run_agent(q, mode="live", client=http_client, llm=None)
        assert r.mode == "live" and r.error is None
        assert r.tool_calls and any(t["ok"] for t in r.tool_calls)
        assert r.answer.strip()
