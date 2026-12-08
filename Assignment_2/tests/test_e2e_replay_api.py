"""E2E (REPLAY mode, deterministic test planner): the three required use cases through the A2 HTTP API.

Checks the full request path UI/API -> run_agent -> tools -> replay fixtures -> live evaluators, the mode label,
tool-call summaries, grounding and that no LLM is claimed. Replay fixtures are SYNTHETIC.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

USE_CASES = [
    ("Which camera detected the most rice pests in the last 30 minutes? Show the supporting data.",
     {"aggregate_detections"}),
    ("What might rice blast detections on CAM03 mean, and what should I inspect next?",
     {"search_pest_knowledge", "assess_risk"}),
    ("Generate a monitoring report for all five cameras and highlight missing or low-confidence evidence.",
     {"generate_report"}),
]


@pytest.fixture(scope="module")
def client():
    from src.api.main import app
    return TestClient(app)


def test_health_labels_replay_and_no_llm(client, monkeypatch):
    h = client.get("/health").json()
    assert h["status"] == "ok"
    assert h["llm_provider"] == "deterministic-test"


@pytest.mark.parametrize("question,expected_tools", USE_CASES)
def test_use_case_via_api(client, question, expected_tools):
    r = client.post("/api/v1/ask", json={"question": question, "mode": "replay"})
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["mode"] == "replay"
    assert "REPLAY" in out["data_label"]
    assert out["llm_provider"] == "deterministic-test", "must not claim an LLM run"
    assert out["error"] is None
    tools = {t["tool"] for t in out["tool_calls"]}
    assert expected_tools <= tools, tools
    assert len(out["tool_calls"]) <= 6, "bounded tool budget"
    assert all({"tool", "args", "ok", "latency_ms"} <= set(t) for t in out["tool_calls"])
    assert out["answer"].strip()
    assert out.get("scores") is not None, out.get("scores_error")


def test_invalid_camera_is_reported_not_invented(client):
    out = client.post("/api/v1/ask", json={"question": "Show detections for CAM09 in the last 30 minutes.",
                                           "mode": "replay"}).json()
    assert "CAM09" in out["answer"]
    assert not any(t["ok"] for t in out["tool_calls"])


def test_context_endpoint_replay(client):
    c = client.get("/api/v1/context", params={"mode": "replay", "since": "-30m"}).json()
    assert c["mode"] == "replay"
    assert c["aggregate"] and c["status"]
