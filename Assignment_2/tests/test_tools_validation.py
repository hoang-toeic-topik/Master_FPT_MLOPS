import pytest
from src.tools import tools as T
from src.tools.a1_client import ReplayA1Client

C = ReplayA1Client()


@pytest.mark.parametrize("fn,args", [
    (T.get_detection_history, {"camera_ids": ["CAM01"]}),
    (T.aggregate_detections, {"camera_id": "CAM01"}),
    (T.get_stream_status, {"camera": "CAM01"}),
    (T.search_pest_knowledge, {"query": "blast", "k": 3}),
    (T.get_weather, {"lat": 1.0}),
])
def test_unknown_keys_rejected(fn, args):
    r = fn(args, C)
    assert not r.ok and r.error["code"] == "INVALID_ARGUMENT" and "extra" in r.error["message"].lower()


def test_unknown_keys_rejected_risk_and_report():
    assert T.assess_risk({"camera_id": "CAM03", "class_name": "rice blast", "foo": 1}).error["code"] == "INVALID_ARGUMENT"
    assert T.generate_report({"title": "x", "cams": []}, {}).error["code"] == "INVALID_ARGUMENT"


def test_valid_args_still_ok():
    assert T.get_detection_history({"camera_id": "CAM01", "since": "-30m", "limit": 5}, C).ok
    assert T.get_stream_status({"camera_ids": ["CAM09"]}, C).error["code"] == "NOT_FOUND"
