"""gRPC client used by the prediction worker. Retries are OFF by default."""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import grpc

from src.common.frames import Detection, FramePacket, PredictedFrame, iso, utcnow
from src.common.gen import inference_pb2 as pb
from src.common.gen import inference_pb2_grpc as pbg


class ModelServerError(RuntimeError):
    def __init__(self, msg: str, code: grpc.StatusCode | None = None):
        super().__init__(msg)
        self.code = code


class InferenceClient:
    def __init__(self, target: str = "127.0.0.1:50051", timeout_s: float = 5.0, retries: int = 0,
                 jpeg_quality: int = 90):
        self.target, self.timeout_s, self.retries, self.q = target, timeout_s, retries, jpeg_quality
        self.channel = grpc.insecure_channel(target, options=[("grpc.max_send_message_length", 64 << 20),
                                                              ("grpc.max_receive_message_length", 64 << 20)])
        self.stub = pbg.InferenceServiceStub(self.channel)
        self._pool = ThreadPoolExecutor(5, thread_name_prefix="jpeg-enc")  # cv2 releases the GIL

    def _call(self, fn, req, timeout=None):
        last = None
        for attempt in range(self.retries + 1):
            try:
                return fn(req, timeout=timeout or self.timeout_s)
            except grpc.RpcError as e:
                last = e
                if e.code() not in (grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED):
                    break
                time.sleep(0.1 * (attempt + 1))
        raise ModelServerError(f"model server {self.target}: {last.code().name}: {last.details()}", last.code())

    def predict_batch(self, packets: list[FramePacket], conf: float = 0.0, iou: float = 0.0):
        frames = []
        encoded = self._pool.map(lambda p: cv2.imencode(".jpg", p.image, [cv2.IMWRITE_JPEG_QUALITY, self.q]), packets)
        for p, (ok, buf) in zip(packets, encoded):
            if not ok:
                raise ValueError(f"JPEG encode failed for {p.stream_id}/{p.frame_id}")
            h, w = p.image.shape[:2]
            sx, sy = p.scale_to_original
            frames.append(pb.FrameInput(stream_id=p.stream_id, frame_id=p.frame_id, image_jpeg=buf.tobytes(),
                                        width=w, height=h, scale_to_original_x=sx, scale_to_original_y=sy,
                                        captured_at=iso(p.captured_at)))
        t0 = time.perf_counter()
        resp = self._call(self.stub.PredictBatch,
                          pb.PredictBatchRequest(frames=frames, conf_threshold=conf, iou_threshold=iou))
        rpc_ms = (time.perf_counter() - t0) * 1000
        if len(resp.results) != len(packets):
            raise ModelServerError(f"expected {len(packets)} results, got {len(resp.results)}")
        now = utcnow()
        out = []
        for p, r in zip(packets, resp.results):
            if r.stream_id != p.stream_id or r.frame_id != p.frame_id:
                raise ModelServerError(f"result order mismatch: {r.stream_id}/{r.frame_id} vs {p.stream_id}/{p.frame_id}")
            dets = [Detection(d.class_id, d.class_name, d.confidence, (d.x1, d.y1, d.x2, d.y2)) for d in r.detections]
            out.append(PredictedFrame(packet=p, detections=dets, inferred_at=now, batch_size=resp.batch_size,
                                      model_latency_ms=resp.model_latency_ms, model_id=resp.model_id,
                                      model_version=resp.model_version, runtime=resp.runtime,
                                      extra={"forward_latency_ms": resp.forward_latency_ms, "rpc_ms": rpc_ms}))
        meta = {"batch_size": resp.batch_size, "model_latency_ms": resp.model_latency_ms,
                "forward_latency_ms": resp.forward_latency_ms, "rpc_ms": rpc_ms, "model_id": resp.model_id,
                "model_version": resp.model_version, "runtime": resp.runtime}
        return out, meta

    def get_model_info(self) -> dict:
        i = self._call(self.stub.GetModelInfo, pb.ModelInfoRequest())
        return {"model_id": i.model_id, "model_version": i.model_version, "runtime": i.runtime,
                "class_names": list(i.class_names), "input_size": i.input_size, "max_batch": i.max_batch,
                "is_mock": i.is_mock, "sha256": i.sha256}

    def health(self, timeout_s: float = 2.0) -> dict:
        r = self._call(self.stub.Health, pb.HealthRequest(), timeout=timeout_s)
        return {"ok": r.ok, "status": r.status}

    def close(self):
        self._pool.shutdown(wait=False)
        self.channel.close()
