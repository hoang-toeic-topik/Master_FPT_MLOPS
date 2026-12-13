"""Separate gRPC model-serving process (agrivision.v1.InferenceService).

uv run python -m src.model_server.server --model-dir models/current --backend onnx --device cpu --port 50051
Backends: onnx (default, ORT CPU/CUDA), openvino (CPU), torch (Ultralytics .pt), onnx-trt, mock.
One PredictBatch RPC == one batched forward pass. Real backends FAIL if the bundle is missing (no mock fallback).
"""
from __future__ import annotations

import argparse
import logging
import os
import signal
import threading
import time
from concurrent import futures

import cv2
import grpc
import numpy as np

from src.common.gen import inference_pb2 as pb
from src.common.gen import inference_pb2_grpc as pbg

from .backends import Backend, MockBackend, build_backend
from .preprocess import reverse_boxes

log = logging.getLogger("model_server")


def _decode_jpeg(data: bytes):
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None


class InferenceServicer(pbg.InferenceServiceServicer):
    def __init__(self, backend: Backend, max_batch: int = 5, conf: float = 0.25, iou: float = 0.7):
        self.b, self.max_batch, self.conf, self.iou = backend, max_batch, conf, iou
        self.lock = threading.Lock()  # single model worker: serialize forwards
        self.pool = futures.ThreadPoolExecutor(max_batch, thread_name_prefix="jpeg-dec")  # cv2 releases the GIL

    def PredictBatch(self, req, ctx):
        n = len(req.frames)
        if n == 0 or n > self.max_batch:
            ctx.abort(grpc.StatusCode.INVALID_ARGUMENT, f"batch size {n} not in [1, {self.max_batch}]")
        conf = req.conf_threshold or self.conf
        iou = req.iou_threshold or self.iou
        t0 = time.perf_counter()
        images, sizes = [], []
        decoded = self.pool.map(_decode_jpeg, [f.image_jpeg for f in req.frames])
        for i, (f, im) in enumerate(zip(req.frames, decoded)):
            if im is None:
                ctx.abort(grpc.StatusCode.INVALID_ARGUMENT, f"frame {i} ({f.stream_id}/{f.frame_id}): undecodable image")
            images.append(im)
            sizes.append((im.shape[1], im.shape[0]))
        names = self.b.class_names
        results = []
        with self.lock:
            if isinstance(self.b, MockBackend):
                per, fwd = self.b.predict_ids([(f.stream_id, f.frame_id) for f in req.frames], sizes, conf)
                per = [[(c, s, np.array(bx, np.float32)) for c, s, bx in d] for d in per]
                enc_space = True
            else:
                dets, fwd, metas = self.b.predict(images, conf, iou)
                enc_space = False
        for i, f in enumerate(req.frames):
            w, h = sizes[i]
            sx = f.scale_to_original_x or 1.0
            sy = f.scale_to_original_y or 1.0
            out = []
            if enc_space:
                for c, s, bx in per[i]:
                    b = reverse_boxes(bx[None], 1.0, (0, 0), w, h, sx, sy)[0]
                    out.append(pb.Detection(class_id=c, class_name=names[c], confidence=s,
                                            x1=b[0], y1=b[1], x2=b[2], y2=b[3]))
            else:
                boxes, scores, cls = dets[i]
                r, pad = metas[i]
                ob = reverse_boxes(boxes, r, pad, w, h, sx, sy)
                for b, s, c in zip(ob, scores, cls):
                    c = int(c)
                    out.append(pb.Detection(class_id=c, class_name=names[c] if c < len(names) else str(c),
                                            confidence=float(s), x1=b[0], y1=b[1], x2=b[2], y2=b[3]))
            results.append(pb.FrameResult(stream_id=f.stream_id, frame_id=f.frame_id, detections=out,
                                          captured_at=f.captured_at,
                                          original_width=int(round(w * sx)), original_height=int(round(h * sy))))
        total = (time.perf_counter() - t0) * 1000
        return pb.PredictBatchResponse(results=results, batch_size=n, model_latency_ms=total,
                                       forward_latency_ms=fwd, model_id=self.b.model_id,
                                       model_version=self.b.model_version, runtime=self.b.runtime)

    def GetModelInfo(self, req, ctx):
        return pb.ModelInfo(model_id=self.b.model_id, model_version=self.b.model_version, runtime=self.b.runtime,
                            class_names=self.b.class_names, input_size=self.b.input_size,
                            max_batch=self.max_batch, is_mock=self.b.is_mock, sha256=self.b.sha256)

    def Health(self, req, ctx):
        return pb.HealthResponse(ok=True, status=f"serving {self.b.model_id} ({self.b.runtime})")


def serve(backend: Backend, host: str = "127.0.0.1", port: int = 50051, max_batch: int = 5,
          conf: float = 0.25, iou: float = 0.7, warmup: bool = True):
    if warmup and not backend.is_mock:
        dummy = np.full((480, 640, 3), 114, np.uint8)
        backend.predict([dummy] * max_batch, conf, iou)
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4),
                         options=[("grpc.max_receive_message_length", 64 << 20),
                                  ("grpc.max_send_message_length", 64 << 20)])
    pbg.add_InferenceServiceServicer_to_server(InferenceServicer(backend, max_batch, conf, iou), server)
    bound = server.add_insecure_port(f"{host}:{port}")
    if bound == 0:
        raise RuntimeError(f"cannot bind {host}:{port}")
    server.start()
    return server, bound


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", default=os.environ.get("MODEL_DIR", "models/current"))
    ap.add_argument("--backend", default=os.environ.get("MODEL_BACKEND", "onnx"),
                    choices=["onnx", "openvino", "torch", "onnx-trt", "mock"])
    ap.add_argument("--device", default=os.environ.get("MODEL_DEVICE", "cuda"), help="cuda (default) | cpu baseline")
    ap.add_argument("--half", action="store_true", help="FP16 (torch CUDA / TensorRT EP only)")
    ap.add_argument("--onnx-path", default=None, help="override ONNX/IR file (e.g. INT8 model)")
    ap.add_argument("--imgsz", type=int, default=0, help="override input size (640/416/320), needs dynamic ONNX")
    ap.add_argument("--threads", type=int, default=0, help="intra-op CPU threads (0 = runtime default)")
    ap.add_argument("--mock-manifest", default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=int(os.environ.get("MODEL_GRPC_PORT", 50051)))
    ap.add_argument("--max-batch", type=int, default=5)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.7)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    backend = build_backend(a.backend, None if a.backend == "mock" else a.model_dir, a.device, a.half,
                            a.mock_manifest, a.threads, a.imgsz, a.onnx_path)
    server, port = serve(backend, a.host, a.port, a.max_batch, a.conf, a.iou)
    log.info("model server on %s:%d model=%s runtime=%s mock=%s classes=%d imgsz=%d",
             a.host, port, backend.model_id, backend.runtime, backend.is_mock, len(backend.class_names),
             backend.input_size)
    stop = threading.Event()

    def _on_signal(signum, _frame):
        log.info("received %s, shutting down", signal.Signals(signum).name)
        stop.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, _on_signal)  # explicit: also works when SIGINT was SIG_IGN (background job)
    print(f"READY {a.host}:{port}", flush=True)
    while not stop.wait(0.5):  # short timed waits so the main thread always gets to run signal handlers
        pass
    server.stop(grace=2).wait(5)
    log.info("model server stopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
