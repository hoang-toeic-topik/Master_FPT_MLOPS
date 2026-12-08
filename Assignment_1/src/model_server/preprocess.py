"""Letterbox preprocessing and coordinate reversal (pure numpy/cv2, no torch)."""
from __future__ import annotations

import cv2
import numpy as np


def letterbox(img: np.ndarray, size: int = 640, pad_value: int = 114):
    """Resize keeping aspect ratio and pad to size x size. Returns (img, ratio, (pad_x, pad_y))."""
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    if (nw, nh) != (w, h):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw, dh = (size - nw) / 2, (size - nh) / 2
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    out = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(pad_value,) * 3)
    return out, r, (left, top)


def to_chw_batch(imgs: list[np.ndarray], half: bool = False) -> np.ndarray:
    """BGR HWC uint8 list -> RGB NCHW float [0,1] stacked into ONE batch array (cv2.dnn: fast, single copy)."""
    arr = cv2.dnn.blobFromImages(imgs, scalefactor=1 / 255.0, swapRB=True, crop=False)
    return arr.astype(np.float16) if half else arr


def reverse_boxes(boxes: np.ndarray, ratio: float, pad: tuple[float, float], enc_w: int, enc_h: int,
                  sx: float = 1.0, sy: float = 1.0) -> np.ndarray:
    """Letterbox xyxy -> encoded-image pixels (clipped) -> original frame pixels (scale_to_original)."""
    b = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
    b[:, [0, 2]] = ((b[:, [0, 2]] - pad[0]) / ratio).clip(0, enc_w)
    b[:, [1, 3]] = ((b[:, [1, 3]] - pad[1]) / ratio).clip(0, enc_h)
    b[:, [0, 2]] *= sx
    b[:, [1, 3]] *= sy
    return b


def nms_numpy(boxes: np.ndarray, scores: np.ndarray, iou: float) -> np.ndarray:
    order = scores.argsort()[::-1]
    keep = []
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while order.size:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0]); yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2]); yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        ov = inter / (area[i] + area[order[1:]] - inter + 1e-9)
        order = order[1:][ov <= iou]
    return np.array(keep, dtype=np.int64)


def decode_onnx_output(out: np.ndarray, conf: float, iou: float, max_det: int = 300):
    """Decode one image's ONNX output. Supports both Ultralytics layouts:
    - raw (4+nc, anchors): cx,cy,w,h + class scores, NMS NOT embedded -> class-aware NMS here
    - end2end (max_det, 6): x1,y1,x2,y2,score,class (NMS-free YOLO26 head, exported with nms=False)
    Returns (boxes_xyxy[N,4], scores[N], class_ids[N]) in letterbox pixels."""
    out = out.astype(np.float32)
    if out.ndim == 2 and out.shape[-1] == 6 and out.shape[0] != 6:
        m = out[:, 4] >= conf
        o = out[m][:max_det]
        return o[:, :4], o[:, 4], o[:, 5].astype(np.int64)
    p = out.T  # (anchors, 4+nc)
    cls_scores = p[:, 4:]
    cid = cls_scores.argmax(1)
    sc = cls_scores[np.arange(len(cid)), cid]
    m = sc >= conf
    p, sc, cid = p[m], sc[m], cid[m]
    xy = p[:, :2]; wh = p[:, 2:4]
    boxes = np.concatenate([xy - wh / 2, xy + wh / 2], 1)
    if len(boxes) == 0:
        return boxes, sc, cid
    offs = boxes + cid[:, None].astype(np.float32) * 7680.0  # class-aware NMS
    keep = nms_numpy(offs, sc, iou)[:max_det]
    return boxes[keep], sc[keep], cid[keep]
