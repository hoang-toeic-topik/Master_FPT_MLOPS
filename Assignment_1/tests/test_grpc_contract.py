from datetime import datetime, timezone

import numpy as np
import pytest

from src.common.frames import FramePacket
from src.model_server.backends import MockBackend
from src.model_server.client import InferenceClient, ModelServerError
from src.model_server.server import serve


@pytest.fixture(scope="module")
def client():
    server, port = serve(MockBackend(), "127.0.0.1", 0, max_batch=5)
    c = InferenceClient(f"127.0.0.1:{port}", timeout_s=5)
    yield c
    c.close(); server.stop(0)


def _pk(sid, fid, w=320, h=240, ow=640, oh=480):
    return FramePacket(sid, fid, datetime.now(timezone.utc), np.full((h, w, 3), 100, np.uint8), ow, oh)


def test_batch_of_5_order_and_ids(client):
    pks = [_pk(f"CAM0{i}", 100 + i) for i in range(5, 0, -1)]
    out, meta = client.predict_batch(pks)
    assert meta["batch_size"] == 5 and meta["runtime"] == "mock" and meta["model_id"] == "mock-detector"
    assert [(o.packet.stream_id, o.packet.frame_id) for o in out] == [(p.stream_id, p.frame_id) for p in pks]
    for o in out:  # boxes scaled to ORIGINAL frame (640x480)
        for d in o.detections:
            assert 0 <= d.bbox_xyxy[0] <= d.bbox_xyxy[2] <= 640 and 0 <= d.bbox_xyxy[1] <= d.bbox_xyxy[3] <= 480
    again, _ = client.predict_batch(pks)  # deterministic per (stream_id, frame_id)
    assert [[d.bbox_xyxy for d in o.detections] for o in out] == [[d.bbox_xyxy for d in o.detections] for o in again]


def test_info_health_and_limits(client):
    info = client.get_model_info()
    assert info["is_mock"] and info["max_batch"] == 5 and info["class_names"] == MockBackend().class_names
    assert client.health()["ok"]
    with pytest.raises(ModelServerError):
        client.predict_batch([_pk("CAM01", i) for i in range(6)])
