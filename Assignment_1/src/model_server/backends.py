"""Inference backends. Each backend does exactly ONE batched forward pass per predict() call.

predict(images: list[np.ndarray BGR]) -> (list[(boxes_lb, scores, cls)], forward_ms, letterbox_meta)
"""
from __future__ import annotations

import hashlib
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .manifest import ModelBundleError, load_manifest, resolve_file, sha256_file
from .preprocess import decode_onnx_output, letterbox, to_chw_batch


_PRE_POOL = ThreadPoolExecutor(5, thread_name_prefix="preprocess")  # cv2 releases the GIL


class Backend:
    model_id = ""
    model_version = ""
    runtime = ""
    is_mock = False
    class_names: list[str] = []
    input_size = 640
    sha256 = ""
    half = False

    def preprocess(self, images):
        batch = np.empty((len(images), 3, self.input_size, self.input_size), np.float16 if self.half else np.float32)

        def one(i):
            lb, r, pad = letterbox(images[i], self.input_size)
            batch[i] = to_chw_batch([lb], half=self.half)[0]
            return r, pad

        return batch, list(_PRE_POOL.map(one, range(len(images))))

    def forward(self, batch: np.ndarray) -> tuple[np.ndarray, float]:
        raise NotImplementedError

    def predict(self, images, conf: float, iou: float):
        batch, metas = self.preprocess(images)
        out, fwd_ms = self.forward(batch)  # ONE forward for the whole batch
        dets = [decode_onnx_output(out[i], conf, iou) for i in range(len(images))]
        return dets, fwd_ms, metas


def _from_manifest(b: Backend, model_dir: str, m: dict, weight_path: Path):
    b.model_id, b.model_version = m["model_id"], m["model_version"]
    b.class_names = list(m["class_names"])
    b.input_size = int(m["input_size"])
    b.sha256 = (m["files"].get("best_pt") or {}).get("sha256") or sha256_file(weight_path)


class TorchBackend(Backend):
    """Ultralytics .pt loaded as a plain nn.Module; batch tensor [N,3,S,S] -> single model(x) call."""

    def __init__(self, model_dir: str, device: str = "cpu", half: bool = False, weights_key: str = "best_pt",
                 threads: int = 0, imgsz: int = 0):
        import torch
        from ultralytics import YOLO

        m = load_manifest(model_dir)
        wp = resolve_file(model_dir, m, weights_key)
        _from_manifest(self, model_dir, m, wp)
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise ModelBundleError("--device cuda requested but CUDA is not available")
        self.torch = torch
        if threads:
            torch.set_num_threads(int(threads))
        if imgsz:
            self.input_size = int(imgsz)
        self.device = torch.device(device)
        self.half = bool(half and self.device.type == "cuda")
        yolo = YOLO(str(wp))
        names = [yolo.names[i] for i in sorted(yolo.names)]
        if names != self.class_names:
            raise ModelBundleError(f"class names in weights {names} != manifest {self.class_names}")
        import os
        use_e2e = os.environ.get("MODEL_TORCH_HEAD", "one2many") == "one2one"
        # Default one2many head + NMS: this is what `ultralytics predict/val` use for this checkpoint (end2end=False
        # after load) and matches the reported test mAP. MODEL_TORCH_HEAD=one2one selects the NMS-free head.
        if use_e2e and getattr(yolo.model.model[-1], "one2one_cv2", None) is not None:
            yolo.model.end2end = True  # YOLO26 NMS-free one2one head -> (B, max_det, 6), no host NMS
        net = yolo.model.fuse() if hasattr(yolo.model, "fuse") else yolo.model
        net = net.to(self.device).eval()
        self.net = net.half() if self.half else net.float()
        self.runtime = f"torch-{self.device.type}-{'fp16' if self.half else 'fp32'}"

    def forward(self, batch):
        torch = self.torch
        x = torch.from_numpy(batch).to(self.device, non_blocking=True)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            y = self.net(x)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000
        if isinstance(y, (list, tuple)):
            y = y[0]
        return y.float().cpu().numpy(), ms


def preload_tensorrt_libs() -> bool:
    """Make the pip TensorRT libs (tensorrt-cu13-libs, in the venv) visible to ORT's TensorRT EP without
    LD_LIBRARY_PATH: dlopen them RTLD_GLOBAL so ORT's later dlopen("libnvinfer.so.10") resolves."""
    import ctypes
    import os
    try:
        import tensorrt_libs
    except ImportError:
        return False
    d = os.path.dirname(tensorrt_libs.__file__)
    for n in ("libnvinfer.so.10", "libnvinfer_plugin.so.10", "libnvonnxparser.so.10"):
        p = os.path.join(d, n)
        if os.path.exists(p):
            ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL)
    return True



def default_onnx(model_dir: str, manifest) -> Path:
    """Prefer optimized/model_640.onnx (one2many + server NMS); fall back to manifest best_onnx only if absent.

    Colab best.onnx was exported nms=False (one2one head) and scores mAP50 ~0.17 on the server path.
    """
    opt = Path(model_dir) / "optimized" / "model_640.onnx"
    return opt if opt.is_file() else resolve_file(model_dir, manifest, "best_onnx")

class OnnxBackend(Backend):
    """ONNX Runtime with a dynamic batch axis; batch array [N,3,S,S] -> single session.run()."""

    def __init__(self, model_dir: str, device: str = "cpu", half: bool = False, trt: bool = False,
                 onnx_path: str | None = None, threads: int = 0, imgsz: int = 0):
        import onnxruntime as ort

        m = load_manifest(model_dir)
        wp = Path(onnx_path) if onnx_path else default_onnx(model_dir, m)
        if not wp.is_file():
            raise ModelBundleError(f"ONNX file not found: {wp}")
        _from_manifest(self, model_dir, m, wp)
        if imgsz:
            self.input_size = int(imgsz)  # dynamic H/W ONNX export required for != export size
        provs = []
        if trt:
            if not preload_tensorrt_libs():
                raise ModelBundleError("TensorRT libs not installed (uv add tensorrt-cu13-libs)")
            if hasattr(ort, "preload_dlls"):
                ort.preload_dlls()
            provs.append(("TensorrtExecutionProvider", {
                "trt_fp16_enable": bool(half), "trt_engine_cache_enable": True,
                "trt_engine_cache_path": str(Path(model_dir) / "trt_cache"),
                "trt_profile_min_shapes": f"images:1x3x{self.input_size}x{self.input_size}",
                "trt_profile_opt_shapes": f"images:5x3x{self.input_size}x{self.input_size}",
                "trt_profile_max_shapes": f"images:5x3x{self.input_size}x{self.input_size}"}))
        if device.startswith("cuda"):
            provs.append("CUDAExecutionProvider")
        provs.append("CPUExecutionProvider")
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = int(threads)
        self.sess = ort.InferenceSession(str(wp), so, providers=provs)
        active = self.sess.get_providers()
        if trt and "TensorrtExecutionProvider" not in active:
            raise ModelBundleError(f"TensorrtExecutionProvider not active (got {active})")
        if device.startswith("cuda") and "CUDAExecutionProvider" not in active and not trt:
            raise ModelBundleError(f"CUDAExecutionProvider not active (got {active})")
        self.in_name = self.sess.get_inputs()[0].name
        self.in_fp16 = "float16" in self.sess.get_inputs()[0].type
        self.half = self.in_fp16
        meta = self.sess.get_modelmeta().custom_metadata_map
        self.onnx_end2end = meta.get("end2end") == "True"
        if self.onnx_end2end:
            import logging
            logging.getLogger("model_server").warning(
                "ONNX %s uses the one2one (NMS-free) head; for the rice model this head scored mAP50 0.168 vs 0.608 for "
                "one2many+NMS on the test split (reports/model/rice_yolo26n_eval_server_paths.json). Prefer the raw "
                "export: --onnx-path <model-dir>/optimized/model_640.onnx", wp.name)
        if "names" in meta:
            import ast
            names_d = ast.literal_eval(meta["names"])
            names = [names_d[i] for i in sorted(names_d)]
            if names != self.class_names:
                raise ModelBundleError(f"ONNX metadata names {names} != manifest {self.class_names}")
        self.providers = active
        ep = active[0].replace("ExecutionProvider", "").lower()
        self.runtime = f"onnxruntime-{ep}-{'fp16' if (half and trt) or self.in_fp16 else 'fp32'}"

    def forward(self, batch):
        t0 = time.perf_counter()
        out = self.sess.run(None, {self.in_name: batch})[0]  # run() returns after outputs copied to host
        return out, (time.perf_counter() - t0) * 1000


class OpenVinoBackend(Backend):
    """OpenVINO CPU runtime reading the same dynamic-batch ONNX (or an OpenVINO IR .xml via --onnx-path).
    Optional dependency (`uv add openvino`); one infer() call per batch."""

    def __init__(self, model_dir: str, onnx_path: str | None = None, threads: int = 0, imgsz: int = 0):
        try:
            import openvino as ov
        except ImportError as e:
            raise ModelBundleError("openvino not installed: `uv add openvino` (CPU-only wheel)") from e
        m = load_manifest(model_dir)
        wp = Path(onnx_path) if onnx_path else default_onnx(model_dir, m)
        _from_manifest(self, model_dir, m, wp)
        if imgsz:
            self.input_size = int(imgsz)
        core = ov.Core()
        cfg = {"PERFORMANCE_HINT": "LATENCY"}
        if threads:
            cfg["INFERENCE_NUM_THREADS"] = int(threads)
        self.compiled = core.compile_model(core.read_model(str(wp)), "CPU", cfg)
        self.runtime = "openvino-cpu"

    def forward(self, batch):
        t0 = time.perf_counter()
        out = self.compiled(batch)[0]
        return np.asarray(out), (time.perf_counter() - t0) * 1000


class MockBackend(Backend):
    """Deterministic fake detector seeded by (stream_id, frame_id). NOT a real model."""

    model_id = "mock-detector"
    model_version = "mock-1"
    runtime = "mock"
    is_mock = True

    def __init__(self, manifest_path: str | None = None):
        mp = Path(manifest_path) if manifest_path else Path(__file__).with_name("mock_manifest.json")
        m = json.loads(mp.read_text())
        self.class_names = list(m["class_names"])
        self.input_size = int(m.get("input_size", 640))
        self.model_version = m.get("model_version", self.model_version)
        self.sha256 = hashlib.sha256(mp.read_bytes()).hexdigest()

    def predict_ids(self, keys, sizes, conf: float):
        """keys: list of (stream_id, frame_id); sizes: list of (w, h) of encoded images. Returns boxes in encoded px."""
        t0 = time.perf_counter()
        res = []
        for (sid, fid), (w, h) in zip(keys, sizes):
            rng = random.Random(f"{sid}:{fid}")
            dets = []
            for _ in range(rng.randint(0, 3)):
                c = rng.randrange(len(self.class_names))
                s = round(rng.uniform(0.3, 0.95), 4)
                if s < conf:
                    continue
                x1, y1 = rng.uniform(0, w * 0.7), rng.uniform(0, h * 0.7)
                bw, bh = rng.uniform(0.05, 0.3) * w, rng.uniform(0.05, 0.3) * h
                dets.append((c, s, (x1, y1, min(w, x1 + bw), min(h, y1 + bh))))
            res.append(dets)
        return res, (time.perf_counter() - t0) * 1000


def build_backend(kind: str, model_dir: str | None, device: str = "cpu", half: bool = False,
                  mock_manifest: str | None = None, threads: int = 0, imgsz: int = 0,
                  onnx_path: str | None = None) -> Backend:
    if kind == "mock":
        return MockBackend(mock_manifest)
    if not model_dir:
        raise ModelBundleError("--model-dir is required for real backends (no silent mock fallback)")
    if kind == "torch":
        return TorchBackend(model_dir, device, half, threads=threads, imgsz=imgsz)
    if kind == "onnx":
        return OnnxBackend(model_dir, device, half, onnx_path=onnx_path, threads=threads, imgsz=imgsz)
    if kind == "onnx-trt":
        return OnnxBackend(model_dir, device, half, trt=True, onnx_path=onnx_path, imgsz=imgsz)
    if kind == "openvino":
        return OpenVinoBackend(model_dir, onnx_path=onnx_path, threads=threads, imgsz=imgsz)
    raise ValueError(f"unknown backend {kind}")
