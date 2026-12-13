from src.agents.graph import _compact, _remember, grounding_check
from src.tools.tools import ToolResult


def _st(ev):
    return {"evidence": ev, "question": "report", "since": None, "until": None}


def test_trailing_zeros_and_separators_are_the_same_number():
    st = _st({"aggregate_detections": {"mean_conf": 0.301, "boxes": 65394}})
    assert grounding_check("mean confidence 0.3010, 65,394 boxes", st)["grounded"]


def test_number_not_in_evidence_is_still_flagged():
    g = grounding_check("mean confidence 0.3020, 999 boxes", _st({"x": {"mean_conf": 0.301}}))
    assert g["unsupported_numbers"] == ["0.3020", "999"]


def test_hosted_llm_sees_all_cameras(monkeypatch):
    data = {"per_camera": {f"CAM0{i}": {"pad": "x" * 1500} for i in range(1, 6)}}
    r = ToolResult(tool="aggregate_detections", ok=True, data=data, source_mode="live")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    assert "CAM05" in _compact(r)
    monkeypatch.setenv("LLM_PROVIDER", "openai_compatible")
    assert len(_compact(r)) == 3500


def test_second_call_of_a_tool_keeps_earlier_evidence():
    ev = {}
    _remember(ev, "search_pest_knowledge", {"results": [{"doc": "rice_blast.md", "sources": [{"url": "https://a"}]}]})
    _remember(ev, "search_pest_knowledge", {"results": [{"doc": "rice_bug.md", "sources": [{"url": "https://b"}]}]})
    assert [r["doc"] for r in ev["search_pest_knowledge"]["results"]] == ["rice_bug.md", "rice_blast.md"]
    _remember(ev, "aggregate_detections", {"boxes": 1430})
    _remember(ev, "aggregate_detections", {"boxes": 77})
    assert ev["aggregate_detections"] == {"boxes": 77}
    assert grounding_check("1,430 boxes before, 77 now", _st(ev))["grounded"]


def test_percent_form_of_a_confidence():
    st = _st({"x": {"mean_conf": 0.385, "max_conf": 0.7246}})
    assert grounding_check("Mean 0.385 (38.5%), max 72.5%", st)["grounded"]
    assert grounding_check("Mean 39.5%", st)["unsupported_numbers"] == ["39.5"]
    assert not grounding_check("38.5 boxes", st)["grounded"]  # only valid as a percentage


def test_vietnamese_number_format():
    st = _st({"x": {"boxes": 29327, "frames": 1998, "mean_conf": 0.417}})
    assert grounding_check("Bệnh đạo ôn: 29.327 lượt, 1.998 khung hình, độ tin cậy 0,4170 hay 0.417", st)["grounded"]
    assert grounding_check("Bệnh đạo ôn: 29.328 lượt", st)["unsupported_numbers"] == ["29.328"]
    assert not grounding_check("Rice blast: 29.327 boxes", st)["grounded"]  # in English this is a decimal
