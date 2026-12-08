from pathlib import Path

from src.streaming.config import expand_env, load_streams

REPO = Path(__file__).resolve().parents[1]


def test_load_default_config():
    cfg = load_streams(REPO / "config" / "streams.yaml")
    ids = [s.stream_id for s in cfg.streams]
    assert ids == ["CAM01", "CAM02", "CAM03", "CAM04", "CAM05"]
    assert all(s.infer_fps > 0 and s.reconnect_seconds > 0 for s in cfg.streams)
    assert cfg.streams[3].source_type == "phone" and cfg.streams[3].source_mode == "real"


def test_env_expansion(monkeypatch):
    monkeypatch.setenv("MEDIAMTX_HOST", "10.1.2.3")
    cfg = load_streams(REPO / "config" / "streams.yaml")
    assert cfg.streams[0].url == "rtsp://10.1.2.3:8554/av1"
    monkeypatch.delenv("MEDIAMTX_HOST")
    assert expand_env("${MEDIAMTX_HOST:-127.0.0.1}") == "127.0.0.1"


def test_simulate_phones_and_local_files():
    cfg = load_streams(REPO / "config" / "streams.yaml", simulate_phones=True)
    assert cfg.streams[4].source_mode == "simulated" and "SIMULATED" in cfg.streams[4].name
    cfg = load_streams(REPO / "config" / "streams.yaml", local_files=True, synthetic=True)
    assert all(s.url.startswith("file://") and s.is_local_file for s in cfg.streams)
    assert cfg.streams[2].url.endswith("synthetic_av3.mp4")


def test_synthetic_and_simulated_names_are_explicit():
    cfg = load_streams(REPO / "config" / "streams.yaml", local_files=True, synthetic=True)
    names = [s.name for s in cfg.streams]
    assert names[0] == "AV1 SYNTHETIC test stream (placeholder for rice bug feed)"
    assert names[3] == "AV4 SYNTHETIC test stream (placeholder for phone1 feed)"
    for s in cfg.streams:
        assert "SYNTHETIC" in s.name and "YouTube" not in s.name and s.source_mode == "simulated"
    cfg = load_streams(REPO / "config" / "streams.yaml", simulate_phones=True)
    assert cfg.streams[3].name == "AV4 phone1 SIMULATED from file (av1_rice_bug.mp4)"
    assert cfg.streams[4].name == "AV5 phone2 SIMULATED from file (av2_leaf_roller.mp4)"
    assert cfg.streams[0].name.startswith("AV1 rice bug")  # real-media mode keeps the configured name
    cfg = load_streams(REPO / "config" / "streams.yaml", local_files=True)
    assert "SIMULATED" in cfg.streams[4].name and cfg.streams[4].url.startswith("file://")
