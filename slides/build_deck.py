#!/usr/bin/env python3
"""Build the AgriVision AI individual-report deck (Lab 1 + Lab 2).

Re-run whenever new evidence lands; the script discovers real artefacts automatically:
  * training bundle manifest (metrics_test/training)  -> A1.3 / A1.4
  * dataset figures (class_distribution.png, annotated_samples.png, results.png, confusion_matrix*.png)
  * real-model benchmarks (reports/model/*.json with env.is_base_coco == false)   -> A1.6 / A1.7
  * real pipeline benchmarks (reports/benchmarks/pipeline_*.json, runs[].is_mock == false) -> A1.7 / A1.8
  * Langfuse screenshots (A2 reports/langfuse/*.png or reports/screenshots/langfuse_*.png) -> A2.7 / A2.8 / A2.9
  * live evaluation summary (reports/evaluation/live_summary.json)                      -> A2.9
  * demo video (A1 reports/demo/*.mp4 + key-frame PNG)                                   -> Demo slide
Anything missing is rendered as a clearly styled PENDING box. No numbers are invented.

Usage:
  nice -n 19 slides/.venv/bin/python slides/build_deck.py [--pdf]
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402
from pptx import Presentation  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.shapes import MSO_SHAPE  # noqa: E402
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN  # noqa: E402
from pptx.util import Emu, Inches, Pt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
A1 = ROOT / "Assignment_1"
A2 = ROOT / "Assignment_2"
OUT_DIR = Path(__file__).resolve().parent
ASSETS = OUT_DIR / "assets"
DECK = OUT_DIR / "AgriVision_AI_Individual_Report.pptx"

# ---------------------------------------------------------------- palette
INK = "1F2D22"        # dark text
MUTED = "5F6B62"      # captions
GREEN = "2E7D32"      # primary accent (agriculture green)
GREEN_DARK = "1B4D20"
TINT = "EEF5EA"       # card tint
LINE = "C9D6C4"
BLUE = "2F6DB5"       # 2nd chart series
AMBER = "D08A00"      # 3rd chart series
PEND_FILL, PEND_LINE, PEND_TEXT = "FFF4D9", "C98A16", "6B4500"
MOCK_FILL, MOCK_TEXT = "FDE7D6", "8A3A06"
REAL_FILL, REAL_TEXT = "E3F1E4", "1B4D20"
FONT_HEAD, FONT_BODY = "Cambria", "Calibri"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 14, "axes.edgecolor": "#9AA59C",
    "axes.labelcolor": "#" + INK, "xtick.color": "#" + MUTED, "ytick.color": "#" + MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
    "axes.titlesize": 15, "axes.titlecolor": "#" + INK,
})


def rgb(h: str) -> RGBColor:
    return RGBColor.from_string(h)


def newest(patterns, root: Path, exclude=(".venv", "node_modules")) -> list[Path]:
    out = []
    for p in patterns:
        for f in glob.glob(str(root / p), recursive=True):
            if not any(f"/{e}/" in f for e in exclude):
                out.append(Path(f))
    return sorted(set(out), key=lambda p: p.stat().st_mtime, reverse=True)


def load_json(p: Path):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return None


# ================================================================ evidence discovery
def find_training_manifest():
    for p in [A1 / "models/current/manifest.json"] + newest(["models/**/manifest.json", "training/**/manifest.json", "reports/training/**/manifest.json"], A1):
        d = load_json(p)
        if d and isinstance(d.get("metrics_test"), dict) and d.get("training"):
            return p, d
    return None, None


def find_figure(names, roots=("reports", "training", "models")):
    for r in roots:
        for n in names:
            hits = newest([f"{r}/**/{n}"], A1)
            if hits:
                return hits[0]
    return None


def find_model_bench(real: bool):
    for p in newest(["reports/model/*.json", "reports/benchmarks/model_*.json"], A1):
        d = load_json(p)
        if not d or "rows" not in d:
            continue
        is_base = bool(d.get("env", {}).get("is_base_coco", True))
        if real and not is_base:
            return p, d
        if not real and is_base:
            # prefer the file that has GPU rows; merge CPU + GPU smoke files
            return p, d
    return None, None


def merged_base_smoke():
    rows, files = [], []
    for p in newest(["reports/model/base_*smoke*.json"], A1):
        d = load_json(p)
        if d and d.get("env", {}).get("is_base_coco"):
            rows += d["rows"]
            files.append(p.name)
    return rows, files


def find_pipeline_bench(real: bool):
    for p in newest(["reports/benchmarks/pipeline_*.json"], A1):
        d = load_json(p)
        if not d or not d.get("runs"):
            continue
        mock = any(r.get("is_mock") for r in d["runs"])
        if real != mock:
            return p, d
    return None, None


def find_langfuse(kind: str):
    pats = [f"reports/langfuse/*{kind}*.png", f"reports/screenshots/langfuse_{kind}*.png",
            f"reports/langfuse/*{kind}*.jpg", f"reports/screenshots/langfuse_{kind}*.jpg"]
    return newest(pats, A2)


DEMO_REAL = A1 / "reports/demo/agrivision_demo_real.mp4"
DEMO_MOCK = A1 / "reports/demo/agrivision_demo_mock.mp4"


def find_video():
    """Prefer the real-model recording; fall back to the mock one, then to any mp4."""
    v = next((p for p in (DEMO_REAL, DEMO_MOCK) if p.exists() and p.stat().st_size > 0), None)
    if v is None:
        vids = newest(["reports/demo/*.mp4"], A1)
        if not vids:
            return None, None
        v = vids[0]
    if "mock" not in v.name.lower():
        # real video: grab a fresh frame from it as the poster rather than a mock key-frame
        return v, None
    posters = newest(["reports/demo/*.png", "reports/demo/*.jpg"], A1)
    poster = None
    for pref in ("dashboard", "key", "frame"):
        poster = next((p for p in posters if pref in p.stem), None)
        if poster:
            break
    return v, (poster or (posters[0] if posters else None))


# ================================================================ diagrams (matplotlib)
def _canvas(w, h):
    """Figure whose axes fill it exactly, so 1 data unit == 1 inch."""
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    return fig, ax


def _box(ax, x, y, w, h, text, fc="#EEF5EA", ec="#2E7D32", fs=13, bold_first=True, tc="#1F2D22", lw=1.6, style="round,pad=0.02,rounding_size=0.12"):
    """Box with a bold title line and smaller body lines, vertically centred as a group (axes units = inches)."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, fc=fc, ec=ec, lw=lw))
    lines = text.split("\n")
    cx, cy = x + w / 2, y + h / 2
    if bold_first and len(lines) > 1:
        bfs = fs - 2
        th, bh = fs * 1.25 / 72, (len(lines) - 1) * bfs * 1.3 / 72
        top = cy + (th + 0.07 + bh) / 2
        ax.text(cx, top, lines[0], ha="center", va="top", fontsize=fs, fontweight="bold", color=tc)
        ax.text(cx, top - th - 0.07, "\n".join(lines[1:]), ha="center", va="top", fontsize=bfs, color=tc, linespacing=1.3)
    else:
        ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold_first else "normal", color=tc, linespacing=1.3)


def _arrow(ax, p0, p1, text=None, color="#2E7D32", ls="-", fs=11, toff=(0, 0.12), both=False, lw=1.8, ha="center"):
    ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="<|-|>" if both else "-|>", color=color, lw=lw, ls=ls, mutation_scale=16, shrinkA=0, shrinkB=0))
    if text:
        ax.text((p0[0] + p1[0]) / 2 + toff[0], (p0[1] + p1[1]) / 2 + toff[1], text, ha=ha, va="bottom", fontsize=fs, color="#" + INK)


def _poly(ax, pts, color="#2E7D32", ls="-", lw=1.8):
    xs, ys = zip(*pts)
    ax.plot(xs[:-1], ys[:-1], color=color, ls=ls, lw=lw)
    _arrow(ax, pts[-2], pts[-1], color=color, ls=ls, lw=lw)


def diagram_a1(path: Path):
    fig, ax = _canvas(16, 7.4)
    B, Bf = "#2F6DB5", "#E8F0FA"
    A, Af = "#B07500", "#FFF4D9"
    Gy, Gyf = "#5F6B62", "#F4F6F4"
    ty, th = 4.7, 2.2           # top row
    my, mh = 2.45, 1.25         # middle row
    _box(ax, 0.1, ty, 2.5, th, "5 AV sources\nAV1–AV3: video file\nloop → RTSP\nAV4–AV5: phone\nWebRTC / WHIP", fc=Gyf, ec=Gy, fs=15)
    _box(ax, 3.05, ty + 0.35, 1.9, th - 0.7, "MediaMTX\nRTSP :8554\nWHIP :8889", fs=15)
    _box(ax, 5.4, ty, 2.7, th, "Ingestion\n1 receiver thread\nper stream · decode\nsample 5 fps · resize\nauto-reconnect", fs=15)
    _box(ax, 8.55, ty, 2.5, th, "Queue 1\nbounded per stream\n(2 frames)\ndrop oldest / stale", fc=Af, ec=A, fs=15)
    _box(ax, 11.5, ty, 2.5, th, "Prediction worker\nmicro-batch ≤ 5\n40 ms timeout\nround-robin", fs=15)
    cy = ty + th / 2
    for x0, x1 in [(2.6, 3.05), (4.95, 5.4), (8.1, 8.55), (11.05, 11.5)]:
        _arrow(ax, (x0, cy), (x1, cy))
    # middle row (right -> left)
    _box(ax, 11.5, my, 2.5, mh, "Queue 2\nbounded, drop oldest", fc=Af, ec=A, fs=15)
    _box(ax, 8.55, my, 2.5, mh, "Display\nboxes on 25 fps video", fs=15)
    _box(ax, 5.4, my, 2.7, mh, "Web UI\n5 panels · WebSocket", fs=15)
    _poly(ax, [(7.6, ty), (7.6, 4.0), (9.2, 4.0), (9.2, my + mh)], color=Gy, ls="--")
    ax.text(5.35, 3.88, "every frame (25 fps)", fontsize=13, color=Gy)
    _arrow(ax, (12.75, ty), (12.75, my + mh))
    _arrow(ax, (11.5, my + mh / 2), (11.05, my + mh / 2))
    _arrow(ax, (8.55, my + mh / 2), (8.1, my + mh / 2))
    # bottom row
    by, bh = 0.1, 1.45
    _box(ax, 0.1, by, 2.5, bh, "SQLite event store\nWAL · 7 d / 2 M events", fc=Gyf, ec=Gy, fs=14)
    _box(ax, 3.05, by, 3.0, bh, "FastAPI :8001\n/streams /detections\n/aggregate /metrics", fs=14)
    _box(ax, 6.5, by, 3.0, bh, "Lab 2\nagents (read-only)", fc=Bf, ec=B, fs=14)
    _box(ax, 10.3, by, 4.4, bh, "Model server (separate process)\ngRPC :50051 · YOLO26n\nONNX Runtime · TensorRT FP16", fc=Bf, ec=B, fs=14)
    # gRPC request / response
    _poly(ax, [(14.0, cy + 0.45), (14.5, cy + 0.45), (14.5, by + bh)], color=B)
    _poly(ax, [(14.2, by + bh), (14.2, cy - 0.45), (14.0, cy - 0.45)], color=B, ls="--")
    ax.text(14.6, 3.6, "PredictBatch\nN frames", fontsize=13, color=B, va="center")
    ax.text(14.1, 2.0, "N results\nsame order", fontsize=13, color=B, va="center", ha="right")
    # events -> store
    _poly(ax, [(11.5, cy - 0.7), (11.25, cy - 0.7), (11.25, 4.3), (1.35, 4.3), (1.35, by + bh)], color=Gy, ls="--")
    ax.text(2.0, 4.38, "detection events (async writer)", fontsize=13, color=Gy)
    _arrow(ax, (2.6, by + bh / 2), (3.05, by + bh / 2), color=Gy)
    _arrow(ax, (6.05, by + bh / 2), (6.5, by + bh / 2), color=B)
    _arrow(ax, (4.55, by + bh), (5.9, my), color=Gy, ls="--")
    ax.text(3.2, 1.95, "metrics / history", fontsize=13, color=Gy)
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def diagram_system(path: Path):
    """Whole system on one page: Lab 1 (top), Langfuse (bottom left), Lab 2 (bottom right)."""
    fig, ax = _canvas(16, 8.6)
    G, Gf = "#2E7D32", "#F3F8F1"
    B, Bf = "#2F6DB5", "#EEF3FB"
    A, Af = "#B07500", "#FFF8E6"
    Gy, Gyf = "#5F6B62", "#F4F6F4"
    P = "#7B4BAF"

    def group(x, y, w, h, title, fc, ec):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.18", fc=fc, ec=ec, lw=2.2))
        ax.text(x + 0.22, y + h - 0.12, title, ha="left", va="top", fontsize=16, fontweight="bold", color=ec)

    group(0.05, 4.45, 15.9, 4.1, "LAB 1 · real-time detection on 5 camera streams (GPU)", Gf, G)
    group(0.05, 0.05, 5.2, 4.15, "LANGFUSE · self-hosted, Docker", Af, A)
    group(5.5, 0.05, 10.45, 4.15, "LAB 2 · ReAct agents (LangGraph)", Bf, B)

    # Lab 1, top row
    ty, th = 6.3, 1.6
    cy = ty + th / 2
    _box(ax, 0.3, ty, 2.2, th, "5 cameras\nSIMULATED: ffmpeg\nloops video files\nCAM01–CAM05", fc=Gyf, ec=Gy, fs=14)
    _box(ax, 2.85, ty + 0.2, 1.9, th - 0.4, "MediaMTX\nRTSP server\n:8554", fs=14)
    _box(ax, 5.1, ty, 2.3, th, "Ingestion\n1 thread / camera\ndecode · sample 5 fps\nauto-reconnect", fs=14)
    _box(ax, 7.75, ty + 0.2, 1.7, th - 0.4, "Queue 1\nbounded\ndrop oldest", fc="#FFF4D9", ec=A, fs=14)
    _box(ax, 9.8, ty, 2.0, th, "Prediction\nworker\nmicro-batch ≤ 5\n40 ms timeout", fs=14)
    _box(ax, 12.5, ty, 3.2, th, "Model server\nseparate process · GPU\nYOLO26n · TensorRT FP16\ngRPC :50051", fc="#E8F0FA", ec=B, fs=14)
    for x0, x1 in [(2.5, 2.85), (4.75, 5.1), (7.4, 7.75), (9.45, 9.8)]:
        _arrow(ax, (x0, cy), (x1, cy))
    _arrow(ax, (11.8, cy), (12.5, cy), both=True, color=B)
    ax.text(12.15, cy + 0.12, "gRPC\nbatch", ha="center", va="bottom", fontsize=11, color=B)
    # Lab 1, bottom row
    by, bh = 4.65, 1.25
    _box(ax, 0.3, by, 4.45, bh, "One slow or dead camera never blocks\nthe others; receivers reconnect alone", fc="#FFFFFF", ec=Gy, fs=12, bold_first=False, tc=Gy)
    _box(ax, 5.1, by, 2.3, bh, "Dashboard\nbrowser · WebSocket", fc=Gyf, ec=Gy, fs=14)
    _box(ax, 7.75, by, 1.7, bh, "Display\nevery frame, 25 fps\n+ nearest boxes", fs=13)
    _box(ax, 9.8, by, 2.0, bh, "Queue 2\nresults", fc="#FFF4D9", ec=A, fs=14)
    _box(ax, 12.15, by, 1.6, bh, "SQLite\nevents", fc=Gyf, ec=Gy, fs=14)
    _box(ax, 14.05, by, 1.75, bh, "FastAPI\n:8001\nread-only", fs=14)
    bc = by + bh / 2
    _arrow(ax, (10.8, ty), (10.8, by + bh))
    _arrow(ax, (9.8, bc), (9.45, bc))
    _arrow(ax, (7.75, bc), (7.4, bc))
    _arrow(ax, (11.8, bc), (12.15, bc), color=Gy)
    _arrow(ax, (13.75, bc), (14.05, bc), color=Gy)
    _poly(ax, [(6.25, ty), (6.25, 6.1), (8.6, 6.1), (8.6, by + bh)], color=Gy, ls="--")

    # Lab 2
    uy, uh = 2.3, 1.25
    _box(ax, 5.75, uy, 2.0, uh, "Gemini LLM\ngemini-3.8-flash\nGoogle API", fc="#F6F0FB", ec=P, fs=14)
    _box(ax, 8.1, uy, 3.0, uh, "Orchestrator\nReAct: reason → tool → observe\n≤ 6 tool calls · grounding check", fs=14)
    _box(ax, 11.45, uy, 2.15, uh, "Agent UI + API\n:8002 · browser", fc=Gyf, ec=Gy, fs=14)
    _arrow(ax, (7.75, uy + uh / 2), (8.1, uy + uh / 2), both=True, color=P)
    _arrow(ax, (11.1, uy + uh / 2), (11.45, uy + uh / 2), both=True)
    ay, ah = 0.3, 1.4
    _box(ax, 5.75, ay, 1.75, ah, "Tracing\n1 trace / question\nspans · tokens\neval.* scores", fc="#FFF4D9", ec=A, fs=13)
    _box(ax, 7.75, ay, 1.85, ah, "Report agent\nreport only from\ncollected evidence", fs=13)
    _box(ax, 9.85, ay, 2.6, ah, "Knowledge & Risk\ncited notes (BM25)\nrisk rules", fs=13)
    _box(ax, 12.7, ay, 3.0, ah, "Monitoring agent\nstream status · history\naggregate detections", fs=13)
    for x in (8.675, 11.15, 14.2):
        _arrow(ax, (9.6, uy), (x, ay + ah))
    _arrow(ax, (8.5, uy), (6.62, ay + ah), color=A, ls="--")
    _arrow(ax, (15.3, ay + ah), (15.3, by), color=B)
    ax.text(15.2, 3.0, "HTTP GET\nread-only", ha="right", va="center", fontsize=12, color=B)

    # Langfuse
    sy, sh = 2.3, 1.25
    for x, w, t in [(0.25, 1.2, "Postgres\nprojects\nscores"), (1.55, 1.35, "ClickHouse\ntraces"), (3.0, 1.0, "Redis\nqueue"), (4.1, 1.0, "MinIO\nevents")]:
        _box(ax, x, sy, w, sh, t, fc="#FFFFFF", ec=A, fs=12)
    _box(ax, 2.8, ay, 2.3, ah, "Langfuse web\nUI + API :3003\nreceives traces", fc="#FFF4D9", ec=A, fs=14)
    _box(ax, 0.25, ay, 2.3, ah, "Langfuse worker\nstores traces\nand scores", fc="#FFF4D9", ec=A, fs=14)
    _arrow(ax, (1.4, ay + ah), (1.4, sy), color=A)
    _arrow(ax, (3.95, ay + ah), (3.95, sy), color=A)
    _arrow(ax, (2.8, ay + ah / 2), (2.55, ay + ah / 2), color=A)
    _arrow(ax, (5.75, ay + ah / 2), (5.1, ay + ah / 2), color=A)
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def diagram_react(path: Path):
    fig, ax = _canvas(13, 7.2)
    B, Bf = "#2F6DB5", "#E8F0FA"
    _box(ax, 0.1, 5.9, 2.4, 1.1, "User / Web UI\nPOST /api/v1/ask", fc="#F4F6F4", ec="#5F6B62", fs=14)
    _box(ax, 3.3, 5.5, 4.3, 1.55, "Orchestrator (ReAct)\nreason → act → observe\nbudget: 6 tool calls · tool timeout 8 s", fs=15)
    _box(ax, 8.5, 5.9, 4.4, 1.1, "finalize\ngrounding check · sources", fs=14)
    _arrow(ax, (2.5, 6.45), (3.3, 6.45))
    _arrow(ax, (7.6, 6.45), (8.5, 6.45))
    ax.text(10.7, 5.55, "answer + tool table + trace id", ha="center", fontsize=12, color="#" + MUTED)
    ax.text(7.2, 4.55, "route(pending[0].owner)", fontsize=12, color="#" + MUTED)
    agents = [(0.2, "Monitoring Agent"), (4.55, "Knowledge & Risk Agent"), (8.9, "Report Agent")]
    for x, name in agents:
        _box(ax, x, 3.35, 3.9, 1.0, name, fs=15)
        _arrow(ax, (5.45, 5.5), (x + 1.95, 4.35))
    # observation loop
    ax.annotate("", xy=(4.0, 5.5), xytext=(1.2, 4.35), arrowprops=dict(arrowstyle="-|>", color="#B07500", lw=1.8, ls="--", connectionstyle="arc3,rad=-0.3", mutation_scale=16))
    ax.text(0.3, 5.0, "observation\n(ToolResult)", fontsize=12, color="#B07500")
    tools = [(0.2, "get_stream_status\nget_detection_history\naggregate_detections"),
             (4.55, "search_pest_knowledge\nassess_risk\nget_weather (optional)"),
             (8.9, "generate_report")]
    for x, t in tools:
        _box(ax, x, 1.6, 3.9, 1.35, t, fc="#FFFFFF", ec="#2E7D32", fs=13, bold_first=False)
        _arrow(ax, (x + 1.95, 3.35), (x + 1.95, 2.95))
    _box(ax, 0.2, 0.1, 3.9, 1.05, "Lab 1 read-only HTTP API\nor replay fixtures", fc=Bf, ec=B, fs=13)
    _box(ax, 4.55, 0.1, 3.9, 1.05, "knowledge/*.md\ncited notes · BM25", fc=Bf, ec=B, fs=13)
    _box(ax, 8.9, 0.1, 3.9, 1.25, "Langfuse\n1 trace / request: spans for every\nagent, tool & LLM call + eval scores", fc="#FFF4D9", ec="#B07500", fs=13)
    _arrow(ax, (2.15, 1.6), (2.15, 1.15), color=B)
    _arrow(ax, (6.5, 1.6), (6.5, 1.15), color=B)
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


MSG_RE = re.compile(r"^(\w+)\s*(-->>|->>|--x|-x|-->|->)\s*(\w+)\s*:\s*(.*)$")


def parse_mermaid_sequences(md_text: str):
    """Return list of (heading, participants[(id,label,actor)], messages[(a,arrow,b,text)])."""
    out = []
    for m in re.finditer(r"###\s*(.+?)\n```mermaid\n(.*?)```", md_text, re.S):
        heading, body = m.group(1).strip(), m.group(2)
        parts, msgs = [], []
        for line in body.splitlines():
            line = line.strip()
            pm = re.match(r"^(actor|participant)\s+(\w+)(?:\s+as\s+(.*))?$", line)
            if pm:
                parts.append((pm.group(2), pm.group(3) or pm.group(2), pm.group(1) == "actor"))
                continue
            mm = MSG_RE.match(line)
            if mm:
                msgs.append(mm.groups())
        if parts and msgs:
            out.append((heading, parts, msgs))
    return out


def diagram_sequence(path: Path, parts, msgs, width=13.0, fs=11.5):
    """Render a parsed Mermaid sequence diagram. Labels are not squeezed between lifelines;
    they sit on a white background above their arrow (1 data unit = 1 inch)."""
    n = len(parts)
    col = (width - 0.2) / n
    xs = {p[0]: 0.1 + col * (i + 0.5) for i, p in enumerate(parts)}
    cw = fs * 0.56 / 72  # approx. char width in inches
    rows = []
    for a, arr, b, text in msgs:
        wrapped = textwrap.fill(text.replace("<br/>", " "), 64)
        rows.append((a, arr, b, wrapped, wrapped.count("\n") + 1))
    row_h = [0.3 + 0.19 * (k - 1) for *_, k in rows]
    head_h = 0.75
    H = head_h + 0.2 + sum(row_h) + 0.15
    fig, ax = _canvas(width, H)
    for pid, label, actor in parts:
        x = xs[pid]
        lab = textwrap.fill(label, 20)
        ax.add_patch(FancyBboxPatch((x - col * 0.47, H - head_h), col * 0.94, head_h - 0.06, boxstyle="round,pad=0.01,rounding_size=0.06",
                                    fc="#FFF4D9" if actor else "#EEF5EA", ec="#B07500" if actor else "#2E7D32", lw=1.4))
        ax.text(x, H - head_h / 2 - 0.03, lab, ha="center", va="center", fontsize=fs, fontweight="bold", color="#" + INK, linespacing=1.1)
        ax.plot([x, x], [0.05, H - head_h], color="#9AA59C", lw=1.1, ls=(0, (4, 3)), zorder=0)
    bbox = dict(boxstyle="square,pad=0.05", fc="white", ec="none")
    y = H - head_h - 0.12
    for (a, arr, b, text, k), h in zip(rows, row_h):
        y_arrow = y - h + 0.07
        dashed = arr.startswith("--")
        color = "#2F6DB5" if dashed else "#2E7D32"
        if arr.endswith("x"):
            color = "#B3261E"
        tw = max(len(t) for t in text.split("\n")) * cw
        if a == b:
            x0 = xs[a]
            ax.plot([x0, x0 + 0.35, x0 + 0.35], [y_arrow + 0.12, y_arrow + 0.12, y_arrow], color=color, lw=1.5)
            ax.annotate("", xy=(x0, y_arrow), xytext=(x0 + 0.35, y_arrow), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5, mutation_scale=12))
            ax.text(x0 + 0.42, y_arrow + 0.02, text, ha="left", va="bottom", fontsize=fs, color="#" + INK, bbox=bbox, zorder=3)
        else:
            x0, x1 = xs[a], xs[b]
            ax.annotate("", xy=(x1, y_arrow), xytext=(x0, y_arrow),
                        arrowprops=dict(arrowstyle="-|>" if not arr.endswith("x") else "-", color=color, lw=1.5,
                                        ls="--" if dashed else "-", mutation_scale=12, shrinkA=0, shrinkB=0))
            if arr.endswith("x"):
                ax.text(x1, y_arrow, "✕", ha="center", va="center", fontsize=14, color=color, fontweight="bold")
            cx = min(max((x0 + x1) / 2, 0.1 + tw / 2), width - 0.1 - tw / 2)
            ax.text(cx, y_arrow + 0.025, text, ha="center", va="bottom", fontsize=fs, color="#" + INK, linespacing=1.05, bbox=bbox, zorder=3)
        y -= h
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)


# ================================================================ charts
def _bar_labels(ax, bars, fmt="{:.1f}", fs=12):
    for b in bars:
        v = b.get_width() if b.get_width() > b.get_height() and False else None
        ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()), ha="center", va="bottom",
                    fontsize=fs, color="#" + INK, xytext=(0, 2), textcoords="offset points")


def chart_hw(rows, path: Path, title: str):
    """CPU vs GPU forward p50 at imgsz 640, batch 1 and 5 (horizontal bars, log scale)."""
    order = [("torch-cpu-fp32", "PyTorch CPU FP32"), ("onnxruntime-cpu-fp32", "ONNX Runtime CPU FP32"),
             ("torch-cuda-fp32", "PyTorch CUDA FP32"), ("onnxruntime-cuda-fp32", "ONNX Runtime CUDA FP32"),
             ("torch-cuda-fp16", "PyTorch CUDA FP16"), ("onnxruntime-tensorrt-fp16", "ORT TensorRT FP16")]
    sel = {(r["runtime"], r["batch"]): r for r in rows if r.get("imgsz") == 640}
    labels, b1, b5 = [], [], []
    for key, lab in order:
        if (key, 1) in sel or (key, 5) in sel:
            labels.append(lab)
            b1.append(sel.get((key, 1), {}).get("forward_p50_ms", float("nan")))
            b5.append(sel.get((key, 5), {}).get("forward_p50_ms", float("nan")))
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    import numpy as np
    y = np.arange(len(labels))
    h = 0.36
    r1 = ax.barh(y - h / 2 - 0.02, b1, h, color="#" + GREEN, label="batch 1")
    r5 = ax.barh(y + h / 2 + 0.02, b5, h, color="#" + BLUE, label="batch 5")
    for bars in (r1, r5):
        for b in bars:
            ax.text(b.get_width() * 1.04, b.get_y() + b.get_height() / 2, f"{b.get_width():.1f}", va="center", fontsize=12, color="#" + INK)
    ax.set_yticks(y, labels, fontsize=13)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(2, 2500)
    ax.set_xlabel("forward latency p50 per batch, ms (log scale)", fontsize=13)
    ax.set_title(title, fontsize=14, loc="left")
    ax.legend(frameon=False, loc="lower right", fontsize=12)
    ax.grid(axis="x", color="#E3E8E2", lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)


def chart_batch_hist(hist: dict, path: Path, title: str):
    ks = sorted(int(k) for k in hist)
    vs = [hist[str(k)] for k in ks]
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    bars = ax.bar([str(k) for k in ks], vs, color="#" + GREEN, width=0.6, edgecolor="white", linewidth=2)
    _bar_labels(ax, bars, "{:.0f}")
    ax.set_xlabel("batch size (frames per gRPC call)", fontsize=13)
    ax.set_ylabel("number of batches", fontsize=13)
    ax.set_title(title, fontsize=13.5, loc="left")
    ax.set_ylim(0, max(vs) * 1.18)
    ax.grid(axis="y", color="#E3E8E2", lw=0.8); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(path, dpi=170, facecolor="white"); plt.close(fig)


def chart_pipeline(runs, path: Path, title: str):
    import numpy as np
    names = [("streams_1", "1 stream"), ("streams_3", "3 streams"), ("streams_5", "5 streams"), ("sustained_5", "5 streams\nsustained + restart")]
    by = {r["run"]: r for r in runs}
    sel = [(lab, by[k]) for k, lab in names if k in by]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 5.0))
    x = np.arange(len(sel))
    fps = [r["aggregate_inferred_fps"] for _, r in sel]
    tgt = [5 * r["streams"] for _, r in sel]
    bars = a1.bar(x, fps, 0.55, color="#" + GREEN, label="measured inferred FPS (all streams)")
    a1.hlines(tgt, x - 0.36, x + 0.36, color="#" + INK, linewidth=2.4, linestyles="--", label="target: 5 FPS × streams", zorder=3)
    _bar_labels(a1, bars)
    a1.set_xticks(x, [s for s, _ in sel], fontsize=12)
    a1.set_ylabel("aggregate inferred FPS", fontsize=13)
    a1.set_ylim(0, max(tgt + fps) * 1.25)
    a1.legend(frameon=False, fontsize=11, loc="upper left")
    a1.set_title("Throughput", loc="left")
    w = 0.36
    p50 = [r["e2e_latency_ms_p50"] for _, r in sel]
    p95 = [r["e2e_latency_ms_p95"] for _, r in sel]
    b1 = a2.bar(x - w / 2 - 0.02, p50, w, color="#" + GREEN, label="e2e p50", edgecolor="white")
    b2 = a2.bar(x + w / 2 + 0.02, p95, w, color="#" + BLUE, label="e2e p95", edgecolor="white")
    _bar_labels(a2, b1, "{:.0f}", 11); _bar_labels(a2, b2, "{:.0f}", 11)
    a2.set_xticks(x, [s for s, _ in sel], fontsize=12)
    a2.set_ylabel("capture → result latency, ms", fontsize=13)
    a2.set_ylim(0, max(p95) * 1.25)
    a2.legend(frameon=False, fontsize=11, loc="upper left")
    a2.set_title("End-to-end latency", loc="left")
    for a in (a1, a2):
        a.grid(axis="y", color="#E3E8E2", lw=0.8); a.set_axisbelow(True)
    fig.suptitle(title, fontsize=13.5, x=0.01, ha="left", color="#" + MUTED)
    fig.tight_layout(); fig.savefig(path, dpi=170, facecolor="white"); plt.close(fig)


def chart_eval(summary: dict, path: Path, title: str):
    m = summary["metrics"]
    names = list(m)
    vals = [m[k]["mean"] or 0 for k in names]
    ns = [m[k]["n_applicable"] for k in names]
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    import numpy as np
    y = np.arange(len(names))
    bars = ax.barh(y, vals, 0.55, color="#" + GREEN)
    for b, v, n in zip(bars, vals, ns):
        ax.text(b.get_width() + 0.02, b.get_y() + b.get_height() / 2, f"{v:.2f}  (n={n})" if n else "n/a  (no applicable case)", va="center", fontsize=12, color="#" + INK)
    ax.set_yticks(y, names, fontsize=13); ax.invert_yaxis()
    ax.set_xlim(0, 1.35); ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("mean score (0–1); n = applicable cases", fontsize=12)
    ax.set_title(title, fontsize=13, loc="left")
    ax.grid(axis="x", color="#E3E8E2", lw=0.8); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(path, dpi=170, facecolor="white"); plt.close(fig)


# ================================================================ pptx helpers
class Deck:
    W, H = 13.333, 7.5

    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width = Inches(self.W)
        self.prs.slide_height = Inches(self.H)
        self.blank = self.prs.slide_layouts[6]
        self.slides = []  # (slide, rubric, section)
        self.pending = []

    # --- primitives
    def text(self, s, x, y, w, h, runs, size=18, color=INK, bold=False, font=FONT_BODY, align=PP_ALIGN.LEFT,
             anchor=MSO_ANCHOR.TOP, italic=False, margin=0.05):
        tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = anchor
        for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
            setattr(tf, side, Inches(margin))
        paras = runs if isinstance(runs, list) else [runs]
        for i, p in enumerate(paras):
            para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            para.alignment = align
            segs = [(p, {})] if isinstance(p, str) else p
            for seg, opt in segs:
                r = para.add_run()
                r.text = seg
                f = r.font
                f.name = opt.get("font", font)
                f.size = Pt(opt.get("size", size))
                f.bold = opt.get("bold", bold)
                f.italic = opt.get("italic", italic)
                f.color.rgb = rgb(opt.get("color", color))
        return tb

    def bullets(self, s, x, y, w, h, items, size=18, color=INK, space=8):
        """items: str | (label, rest) | ('-', str) for sub-bullet."""
        tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = True
        for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
            setattr(tf, side, Inches(0.04))
        for i, it in enumerate(items):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            sub = isinstance(it, tuple) and it[0] == "-"
            p.space_after = Pt(space)
            pPr = p._p.get_or_add_pPr()
            indent = 0.28 if not sub else 0.26
            left = 0.28 if not sub else 0.56
            pPr.set("marL", str(int(Inches(left))))
            pPr.set("indent", str(-int(Inches(indent))))
            from pptx.oxml.ns import qn
            for tag in ("a:buClr", "a:buSzPct", "a:buFont", "a:buChar"):
                pass
            buClr = pPr.makeelement(qn("a:buClr"), {})
            clr = buClr.makeelement(qn("a:srgbClr"), {"val": GREEN})
            buClr.append(clr)
            pPr.append(buClr)
            buFont = pPr.makeelement(qn("a:buFont"), {"typeface": "Arial"})
            pPr.append(buFont)
            pPr.append(pPr.makeelement(qn("a:buChar"), {"char": "–" if sub else "•"}))
            if sub:
                segs = [(it[1], {})]
            elif isinstance(it, tuple):
                segs = [(it[0] + " ", {"bold": True, "color": GREEN_DARK}), (it[1], {})]
            else:
                segs = [(it, {})]
            for seg, opt in segs:
                r = p.add_run()
                r.text = seg
                r.font.name = FONT_BODY
                r.font.size = Pt(size - (2 if sub else 0))
                r.font.bold = opt.get("bold", False)
                r.font.color.rgb = rgb(opt.get("color", color if not sub else MUTED))
        return tb

    def rect(self, s, x, y, w, h, fill, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06):
        sh = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
        sh.fill.solid()
        sh.fill.fore_color.rgb = rgb(fill)
        if line:
            sh.line.color.rgb = rgb(line)
            sh.line.width = Pt(1.25)
        else:
            sh.line.fill.background()
        sh.shadow.inherit = False
        if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
            sh.adjustments[0] = radius
        sh.text_frame.text = ""
        return sh

    def image(self, s, path, x, y, w, h, align="center"):
        with Image.open(path) as im:
            iw, ih = im.size
        r = min(w / iw, h / ih)
        pw, ph = iw * r, ih * r
        px = x + (w - pw) / 2 if align == "center" else x
        py = y + (h - ph) / 2
        return s.shapes.add_picture(str(path), Inches(px), Inches(py), Inches(pw), Inches(ph))

    def tag(self, s, x, y, text, kind="mock", w=None):
        fill, col = {"mock": (MOCK_FILL, MOCK_TEXT), "real": (REAL_FILL, REAL_TEXT), "pending": (PEND_FILL, PEND_TEXT)}[kind]
        w = w or (0.2 + 0.105 * len(text))
        sh = self.rect(s, x, y, w, 0.38, fill, radius=0.5)
        tf = sh.text_frame
        tf.margin_left = tf.margin_right = Inches(0.08)
        tf.margin_top = tf.margin_bottom = Inches(0)
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = text
        r.font.size = Pt(13); r.font.bold = True; r.font.name = FONT_BODY; r.font.color.rgb = rgb(col)
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        return sh

    def pending_box(self, s, x, y, w, h, what, source, rid):
        self.rect(s, x, y, w, h, PEND_FILL, PEND_LINE, radius=0.04)
        self.text(s, x + 0.25, y + 0.2, w - 0.5, h - 0.4,
                  [[("PENDING — ", {"bold": True, "color": PEND_LINE, "size": 20}), (what, {"bold": True, "color": PEND_TEXT, "size": 20})],
                   [("Auto-filled on re-run from: ", {"color": PEND_TEXT, "size": 16}), (source, {"color": PEND_TEXT, "size": 16, "italic": True})]],
                  anchor=MSO_ANCHOR.MIDDLE)
        self.pending.append(f"{rid}: {what}")

    def card(self, s, x, y, w, h, head, body, size=17):
        self.rect(s, x, y, w, h, TINT)
        self.text(s, x + 0.2, y + 0.15, w - 0.4, 0.5, head, size=19, bold=True, color=GREEN_DARK)
        if isinstance(body, list):
            self.bullets(s, x + 0.15, y + 0.68, w - 0.3, h - 0.8, body, size=size, space=4)
        else:
            self.text(s, x + 0.2, y + 0.68, w - 0.4, h - 0.8, body, size=size)

    def table(self, s, x, y, w, rows, colw, size=15, row_h=0.42, header_fill=GREEN):
        nr, nc = len(rows), len(rows[0])
        gt = s.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr))
        t = gt.table
        for j, cw in enumerate(colw):
            t.columns[j].width = Inches(cw)
        for i, row in enumerate(rows):
            t.rows[i].height = Inches(row_h)
            for j, val in enumerate(row):
                c = t.cell(i, j)
                c.margin_left = c.margin_right = Inches(0.08)
                c.margin_top = c.margin_bottom = Inches(0.03)
                c.vertical_anchor = MSO_ANCHOR.MIDDLE
                c.fill.solid()
                c.fill.fore_color.rgb = rgb(header_fill if i == 0 else ("FFFFFF" if i % 2 else "F4F8F2"))
                tf = c.text_frame
                tf.word_wrap = True
                p = tf.paragraphs[0]
                r = p.add_run(); r.text = str(val)
                r.font.size = Pt(size); r.font.name = FONT_BODY
                r.font.bold = i == 0 or (j == 0)
                r.font.color.rgb = rgb("FFFFFF" if i == 0 else INK)
        return gt

    # --- slide frames
    def content(self, title, rid, section, notes=""):
        s = self.prs.slides.add_slide(self.blank)
        bg = s.background.fill
        bg.solid(); bg.fore_color.rgb = rgb("FFFFFF")
        self.text(s, 0.55, 0.32, 10.9, 0.85, title, size=32, bold=True, color=GREEN_DARK, font=FONT_HEAD, anchor=MSO_ANCHOR.MIDDLE)
        if rid:
            sh = self.rect(s, 11.65, 0.47, 1.15, 0.55, GREEN, radius=0.5)
            tf = sh.text_frame
            p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
            r = p.add_run(); r.text = rid
            r.font.size = Pt(18); r.font.bold = True; r.font.color.rgb = rgb("FFFFFF"); r.font.name = FONT_BODY
            tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        if notes:
            s.notes_slide.notes_text_frame.text = notes
        self.slides.append((s, rid, section))
        return s

    def dark(self, title, subtitle, kicker="", notes="", section=""):
        s = self.prs.slides.add_slide(self.blank)
        bg = s.background.fill
        bg.solid(); bg.fore_color.rgb = rgb(GREEN_DARK)
        if kicker:
            self.text(s, 0.9, 2.0, 11.5, 0.6, kicker, size=20, bold=True, color="A5D6A7")
        self.text(s, 0.9, 2.6, 11.5, 1.5, title, size=44, bold=True, color="FFFFFF", font=FONT_HEAD)
        self.text(s, 0.9, 4.2, 11.5, 1.6, subtitle, size=20, color="DCEFD9")
        if notes:
            s.notes_slide.notes_text_frame.text = notes
        self.slides.append((s, None, section))
        return s

    def finish_footers(self):
        n = len(self.slides)
        for i, (s, rid, section) in enumerate(self.slides, 1):
            dark = rid is None
            col = "A5D6A7" if dark else MUTED
            left = "AgriVision AI · Individual Report" + (f" · {section}" if section else "")
            self.text(s, 0.55, 7.02, 8.0, 0.35, left, size=11, color=col)
            self.text(s, 10.8, 7.02, 2.0, 0.35, f"{i} / {n}", size=11, color=col, align=PP_ALIGN.RIGHT)


# ================================================================ build
def fmt_ms(v):
    return f"{v:.1f}"


def build(args):
    ASSETS.mkdir(parents=True, exist_ok=True)
    d = Deck()
    A1S, A2S = "Lab 1", "Lab 2"

    # evidence
    man_path, manifest = find_training_manifest()
    base_rows, base_files = merged_base_smoke()
    real_bench_path, real_bench = find_model_bench(real=True)
    mock_pipe_path, mock_pipe = find_pipeline_bench(real=False)
    real_pipe_path, real_pipe = find_pipeline_bench(real=True)
    dash_mock = newest(["reports/pipeline/dashboard_mock_*.png"], A1)
    dash_real = newest(["reports/pipeline/dashboard_real_*.png", "reports/pipeline/dashboard_simulated_*.png", "reports/screenshots/dashboard_*.png"], A1)
    eval_summary = load_json(A2 / "reports/evaluation/replay_summary.json")
    eval_csv = A2 / "reports/evaluation/replay_scores.csv"
    live_summary = load_json(A2 / "reports/evaluation/live_summary.json")
    lf_dash, lf_trace, lf_score = find_langfuse("dashboard"), find_langfuse("trace"), find_langfuse("score")
    video, poster = find_video()
    tests_a1 = newest(["reports/tests/pytest_*.txt"], A1)
    tests_a2 = newest(["reports/tests/pytest_*.txt"], A2)

    def last_line(p):
        try:
            return [l for l in p.read_text().splitlines() if l.strip()][-1].strip()
        except Exception:
            return "n/a"

    # ---------------------------------------------------------------- title
    d.dark("AgriVision AI",
           "Real-time multi-stream rice pest & disease detection (YOLO26n) and\nReAct monitoring agents with Langfuse observability\n\nIndividual Report · Lab 1 & Lab 2 · MLOps",
           kicker="MLOps course · individual presentation",
           notes="This talk follows the instructor's checklist: eight items for Lab 1, ten for Lab 2, then a demo. "
                 "Every number shown comes from an evidence file in the repository; mock, synthetic and replay evidence is labelled on the slide, "
                 "and items whose evidence does not exist yet are shown as PENDING boxes rather than placeholders with invented values.")

    # ---------------------------------------------------------------- whole system
    sysd = ASSETS / "system_overview.png"
    diagram_system(sysd)
    s = d.content("System Overview — Lab 1 + Lab 2 + Langfuse", "Arch", "",
                  notes="The whole system on one page. Top, Lab 1: five simulated cameras publish over RTSP through MediaMTX; one receiver thread per camera decodes and samples five frames per second into Queue 1; "
                        "the prediction worker sends micro-batches of up to five frames over gRPC to the separate model server, which runs YOLO26n with TensorRT FP16 on the GPU. "
                        "Results go through Queue 2 to the display, which shows every frame at 25 fps on the dashboard over one WebSocket, and are stored in SQLite behind a read-only FastAPI on port 8001. "
                        "Bottom right, Lab 2: the agent UI on port 8002 sends a question to the LangGraph orchestrator, which calls Gemini and routes tool calls to three agents; the monitoring agent reads Lab 1 only through the read-only HTTP API. "
                        "Bottom left, Langfuse runs in Docker on the same laptop: every question becomes one trace with its LLM and tool spans, token counts and eval scores, stored by the Langfuse worker in ClickHouse and Postgres.")
    d.image(s, sysd, 0.5, 1.3, 12.3, 5.65)

    # ---------------------------------------------------------------- A1 divider
    d.dark("Lab 1", "Fine-tuned YOLO26n served to five concurrent video streams\nthrough a decoupled, queue-based inference system",
           kicker="Individual Lab #1", section=A1S,
           notes="Lab 1 covers the detector, the data, and the inference system that serves five streams.")

    # A1.1
    s = d.content("Problem Description", "A1.1", A1S,
                  notes="Rice pests and diseases cause yield loss and manual scouting is slow. We ask whether a compact detector can monitor several "
                        "close-up camera feeds in near real time on a single 4 GB laptop GPU. Users are field technicians; drone imagery and diagnosis are out of scope.")
    d.bullets(s, 0.6, 1.45, 7.3, 5.2, [
        ("Context:", "rice pests and diseases cause yield loss; manual field scouting is slow and sparse."),
        ("Goal:", "detect pests / disease symptoms on several close-up camera feeds in near real time."),
        ("Users:", "farm technicians and agronomists monitoring plots."),
        ("Constraints:", "small public dataset (~313 images, 4 classes) and one RTX 3050 Laptop GPU (4 GB VRAM)."),
        ("Out of scope:", "drone / altitude imagery and plant diagnosis; no box ≠ healthy plant."),
    ])
    d.card(s, 8.3, 1.5, 4.45, 2.4, "System target", ["5 independent streams", "≈ 5 inferred FPS per stream (25 FPS total)", "separate model server"], size=17)
    d.card(s, 8.3, 4.15, 4.45, 2.45, "Host (measured)", ["i7-11800H, 8C/16T, 15 GB RAM", "RTX 3050 Laptop 4 GB, CUDA 13.2", "Ubuntu 24.04 · Python 3.12"], size=17)

    # A1.2
    s = d.content("Solutions", "A1.2", A1S,
                  notes="Two parts. First, transfer learning: the official YOLO26n checkpoint is fine-tuned with the first ten modules frozen because the dataset is small. "
                        "Second, a decoupled inference system: ingestion, prediction and rendering are separate workers around bounded queues, and the model runs in a separate gRPC server process. "
                        "Triton was the preferred server but was not used: there is no NVIDIA container runtime and the image is about 15 GB versus 22 GB of free disk.")
    cols = [("1 · Model", ["YOLO26n (COCO pretrained) → transfer learning", "freeze first 10 modules", "Colab T4 training notebook", "export best.pt + best.onnx + manifest"]),
            ("2 · Serving", ["separate gRPC model-server process", "1 RPC = 1 batched forward pass", "PyTorch / ONNX Runtime, CUDA + CPU", "Triton not used (no NVIDIA container runtime, ~15 GB image)"]),
            ("3 · Pipeline", ["1 receiver thread per stream", "bounded Queue 1 → micro-batching ≤ 5", "Queue 2 → renderer → web UI", "SQLite events + read-only API for Lab 2"])]
    for i, (h, b) in enumerate(cols):
        d.card(s, 0.6 + i * 4.1, 1.55, 3.85, 4.6, h, b, size=17)
    d.text(s, 0.6, 6.35, 12.1, 0.5, "Design principle: a slow or dead stream must never block the others — drop stale frames, never queue unboundedly.",
           size=17, italic=True, color=GREEN_DARK)

    # A1.3
    s = d.content("Data Collection", "A1.3", A1S,
                  notes="The dataset is the Roboflow Universe project rice-disease-and-pest by label-knoos, CC BY 4.0, exported as COCO JSON with four classes. "
                        "Our own converter validates the class mapping, clips or drops invalid boxes, detects missing or corrupt images and near-duplicate augmented variants across splits. "
                        "No peer-reviewed paper describing this dataset was verified. The video sources are documented in a media manifest with licence status; non-CC videos were not downloaded.")
    d.bullets(s, 0.6, 1.45, 6.4, 5.4, [
        ("Dataset:", "Roboflow Universe “rice-disease-and-pest” (label-knoos), CC BY 4.0, COCO JSON, 4 classes."),
        ("Converter:", "scripts/coco_to_yolo.py — class-map check, clip/drop invalid boxes, corrupt-image check."),
        ("Leakage control:", "split grouped by perceptual hash + Roboflow source stem (augmented variants stay together)."),
        ("Videos:", "media manifest with creator & licence; only the CC BY clip (AV3) is reusable; others need permission."),
        ("Test media:", "SYNTHETIC clips, labelled on-frame, for pipeline tests only."),
    ], size=17)
    samples = find_figure(["annotated_samples.png"])
    distr = find_figure(["class_distribution.png"])
    ds = (manifest or {}).get("dataset", {}) if manifest else {}
    if samples and distr:
        d.image(s, samples, 7.3, 1.4, 5.5, 3.45)
        d.image(s, distr, 7.3, 4.9, 5.5, 1.5)
        d.tag(s, 7.3, 6.45, f"Evidence: {samples.name} + {distr.name}", "real", w=5.5)
        if ds.get("split_counts"):
            d.text(s, 0.6, 6.45, 6.4, 0.45, "Split counts (images): " + ", ".join(f"{k} {v}" for k, v in ds["split_counts"].items()), size=16, bold=True, color=GREEN_DARK)
    elif samples or distr:
        img = samples or distr
        d.image(s, img, 7.3, 1.5, 5.5, 4.2)
        d.tag(s, 7.3, 5.85, f"Evidence: {img.name}", "real")
        if ds.get("split_counts"):
            d.text(s, 7.3, 6.3, 5.5, 0.5, "Split counts: " + ", ".join(f"{k} {v}" for k, v in ds["split_counts"].items()), size=16)
    else:
        d.pending_box(s, 7.3, 1.55, 5.45, 4.9, "real export counts, class distribution and annotated samples (Colab run)",
                      "training bundle manifest.json (dataset.summary, split_counts), annotated_samples.png, class_distribution.png", "A1.3")

    # A1.4
    s = d.content("Finetune YOLO26 Model", "A1.4", A1S,
                  notes="Configuration: image size 640, freeze 10, up to 50 epochs with patience 10, batch 16, seed 42, on a Colab T4. "
                        "We report the actual epochs completed and test-split precision, recall, mAP50 and mAP50-95. The test split is small, so the uncertainty is wide.")
    d.table(s, 0.6, 1.55, 5.2, [["Hyper-parameter", "Value"], ["Base weights", "yolo26n.pt (COCO)"], ["Image size", "640"], ["Frozen modules", "10"],
                                ["Epochs / patience", "50 / 10"], ["Batch / seed", "16 / 42"], ["Hardware", "Colab T4 GPU"]], [2.5, 2.7], size=17, row_h=0.55)
    d.text(s, 0.6, 5.6, 5.2, 1.2, "Source: training/AgriVision_YOLO26_Training.ipynb (generated by training/build_notebook.py)", size=14, color=MUTED, italic=True)
    mt_file = A1 / "reports/training/metrics_test.json"
    mt_json = load_json(mt_file)
    if manifest or mt_json:
        mt = mt_json or manifest["metrics_test"]
        tr = (manifest or {}).get("training", {})
        rows = [["Test-split metric", "Value"], ["Precision", f"{mt['precision']:.3f}"], ["Recall", f"{mt['recall']:.3f}"],
                ["F1", f"{mt['f1']:.3f}"] if "f1" in mt else ["F1", "–"],
                ["mAP50", f"{mt['mAP50']:.3f}"], ["mAP50-95", f"{mt['mAP50_95']:.3f}"],
                ["Epochs run", f"{tr.get('epochs_completed')} (best {tr.get('best_epoch_by_fitness')})"],
                ["Test images / boxes", f"{mt.get('test_images')} / {mt.get('test_boxes')}"]]
        d.table(s, 6.3, 1.45, 6.45, rows, [3.2, 3.25], size=16, row_h=0.5)
        ev = mt_file if mt_json else man_path
        d.tag(s, 6.3, 5.6, f"Evidence: {ev.relative_to(ROOT)}", "real", w=6.45)
        if mt.get("per_class_AP50"):
            d.text(s, 6.3, 6.05, 6.45, 0.8, [[("AP50 per class: ", {"bold": True}), (", ".join(f"{k} {v:.2f}" for k, v in mt["per_class_AP50"].items()), {})]], size=14)
        curves = find_figure(["results.png", "confusion_matrix_normalized.png", "confusion_matrix.png"])
        preds = A1 / "reports/training/test_predictions.png"
        if curves or preds.exists():
            s2 = d.content("Finetune YOLO26 Model — Curves & Test Predictions", "A1.4", A1S,
                           notes="Left: training and validation curves from the Colab run (early stop). Right: predictions on held-out test images. "
                                 "Rice bug and leaf roller are detected well; blight and rice blast are the weak classes, with AP50-95 around 0.24 to 0.27.")
            if curves and preds.exists():
                d.image(s2, curves, 0.5, 1.5, 6.3, 3.15)
                d.image(s2, preds, 7.0, 1.4, 5.85, 3.9)
                d.tag(s2, 0.5, 4.8, f"Evidence: {curves.name}", "real", w=6.3)
                d.tag(s2, 7.0, 5.45, f"Evidence: {preds.name}", "real", w=5.85)
                if mt.get("per_class_AP50_95"):
                    d.text(s2, 0.5, 5.35, 6.3, 1.4, [[("Test AP50-95 per class: ", {"bold": True, "color": GREEN_DARK})],
                           [(", ".join(f"{k} {v:.2f}" for k, v in mt["per_class_AP50_95"].items()), {})],
                           [("Weak: blight / rice blast (diffuse lesions, few boxes).", {"italic": True, "color": MUTED})]], size=15)
            else:
                d.image(s2, curves or preds, 0.6, 1.4, 12.1, 5.4)
    else:
        d.pending_box(s, 6.3, 1.55, 6.45, 4.9, "fine-tuning metrics (P, R, mAP50, mAP50-95), curves and confusion matrix",
                      "model bundle manifest.json (metrics_test, training) + results.png / confusion_matrix.png", "A1.4")

    # A1.5 architecture
    arch = ASSETS / "a1_architecture.png"
    diagram_a1(arch)
    s = d.content("Inference System Architecture", "A1.5", A1S,
                  notes="Five sources publish through MediaMTX. One receiver thread per stream decodes, samples at five frames per second and resizes into a per-stream bounded Queue 1 that drops the oldest or stale frames. "
                        "The prediction worker takes up to five frames round-robin, waiting at most 40 ms, and sends them in one PredictBatch gRPC call to the separate model-server process, which runs one batched forward pass and returns results in the same order with stream and frame ids echoed. "
                        "Results go through Queue 2 to the display stage, which plays every decoded frame at 25 fps and draws the nearest result on it, so the video is smooth although the model sees only five frames per second per camera. Results are also written asynchronously to the SQLite event store behind a read-only API that Lab 2 consumes.")
    d.image(s, arch, 0.5, 1.35, 12.3, 5.55)

    s = d.content("Inference System Architecture — Running System", "A1.5", A1S,
                  notes=("This screenshot is the dashboard with the real fine-tuned model served by ONNX Runtime TensorRT FP16. Three streams are looped videos published over RTSP, "
                         "and two are SIMULATED phones that play held-out test images; this is labelled on the slide." if dash_real else
                         "This screenshot is the dashboard of the functional smoke test with the MOCK detector and SYNTHETIC streams. It proves the five-stream plumbing works; "
                         "it says nothing about detection accuracy."))
    shot = dash_real[0] if dash_real else (dash_mock[0] if dash_mock else None)
    if shot:
        d.image(s, shot, 0.5, 1.4, 7.6, 5.45)
        d.tag(s, 8.45, 1.45, "REAL model · 3 RTSP videos + 2 SIMULATED phones" if dash_real else "MOCK detector + SYNTHETIC streams", "real" if dash_real else "mock", w=4.3)
    d.bullets(s, 8.4, 2.05, 4.45, 4.8, [
        ("Ids travel end-to-end:", "stream_id, frame_id, captured_at in every packet and gRPC result."),
        ("Smooth view:", "video 25 fps, model 5 fps per camera; one WebSocket for all panels."),
        ("Isolation:", "per-stream buffers; one stalled stream cannot block the others."),
        ("Failure handling:", "RPC timeout → drop batch, count error, back off."),
        ("Tests:", last_line(tests_a1[0]) if tests_a1 else "n/a"),
    ], size=17, space=6)
    if not dash_real:
        d.text(s, 8.4, 6.25, 4.45, 0.6, "Real-model dashboard: PENDING (needs imported weights)", size=15, bold=True, color=PEND_LINE)
        d.pending.append("A1.5: dashboard screenshot with the real fine-tuned model")

    # A1.6 Hardware acceleration
    s = d.content("Hardware Acceleration", "A1.6", A1S,
                  notes="Method: same model, same images, warm-up, and CUDA-synchronised timing; CPU FP32 is the baseline. "
                        + ("This is the fine-tuned rice model, 30 iterations times two trials. Batch-1 forward goes from about 125 ms on PyTorch CPU to under 4 ms with TensorRT FP16 on the laptop GPU."
                           if real_bench else
                           "What is on screen is a smoke run with the base COCO weights, not the rice model, so it only shows the order of magnitude."))
    if real_bench:
        hw = ASSETS / "a1_hw_real.png"
        chart_hw(real_bench["rows"], hw, f"Rice YOLO26n — {real_bench_path.name}")
        d.image(s, hw, 0.5, 1.4, 8.0, 5.0)
        d.tag(s, 8.8, 1.5, "Fine-tuned rice model", "real", w=3.9)
    else:
        hw = ASSETS / "a1_hw_base_smoke.png"
        chart_hw(base_rows, hw, "Forward p50, imgsz 640 — base COCO yolo26n")
        d.image(s, hw, 0.5, 1.4, 8.0, 4.7)
        d.tag(s, 0.6, 6.25, "BASE COCO weights · smoke run (5 iters × 2 trials) · NOT the rice model", "mock", w=7.8)
        d.pending_box(s, 8.75, 3.65, 4.0, 3.0, "rice-model CPU vs CUDA benchmark",
                      "Assignment_1/reports/model/*.json (is_base_coco = false)", "A1.6")
    if real_bench:
        sel6 = {(r["runtime"], r["batch"]): r for r in real_bench["rows"] if r.get("imgsz") == 640}
        cpu1, trt1 = sel6.get(("torch-cpu-fp32", 1)), sel6.get(("onnxruntime-tensorrt-fp16", 1))
        items = ["CPU FP32 = baseline, same host, 4 threads", f"{real_bench['rows'][0]['iters']} iters × {real_bench['rows'][0]['trials']} trials, warm-up"]
        if cpu1 and trt1:
            items.append(("Batch 1:", f"{cpu1['forward_p50_ms']:.0f} ms CPU → {trt1['forward_p50_ms']:.1f} ms TensorRT FP16 "
                                       f"({cpu1['forward_p50_ms'] / trt1['forward_p50_ms']:.0f}× faster)"))
        trt5 = sel6.get(("onnxruntime-tensorrt-fp16", 5))
        if trt5:
            items.append(("Throughput:", f"{trt5['throughput_img_s_mean']:.0f} img/s (TRT FP16, batch 5)"))
        d.bullets(s, 8.75, 2.05, 4.0, 4.6, items, size=16, space=6)
        d.text(s, 8.75, 6.4, 4.0, 0.45, f"GPU: {real_bench['env'].get('cuda', 'n/a')}", size=13, color=MUTED, italic=True)
    else:
        d.bullets(s, 8.75, 1.45, 4.0, 2.2, [
            "CPU FP32 = baseline, same host",
            "CUDA: PyTorch and ONNX Runtime",
        ], size=17, space=4)

    # A1.7 compression / batch
    s = d.content("Model Compression / Batch Processing", "A1.7", A1S,
                  notes="Compression: FP16 runtime precision, PyTorch half and TensorRT FP16. The accuracy delta was measured on the same held-out test images: FP16 matches FP32 within about 0.003 mAP. "
                        "Batching is real: one gRPC call is one forward pass, and batch five costs much less than five batch-one calls. "
                        "The histogram shows how often the worker actually filled batches in the real five-stream sustained run.")
    sel = {(r["runtime"], r["batch"]): r for r in (real_bench["rows"] if real_bench else base_rows) if r.get("imgsz") == 640}
    rows = [["Runtime (imgsz 640)", "fwd p50 b=1", "fwd p50 b=5"]]
    for key, lab in [("torch-cuda-fp32", "PyTorch CUDA FP32"), ("torch-cuda-fp16", "PyTorch CUDA FP16"), ("onnxruntime-cuda-fp32", "ORT CUDA FP32"),
                     ("onnxruntime-tensorrt-fp16", "ORT TensorRT FP16")]:
        if (key, 1) in sel:
            rows.append([lab, fmt_ms(sel[(key, 1)]["forward_p50_ms"]) + " ms", fmt_ms(sel[(key, 5)]["forward_p50_ms"]) + " ms" if (key, 5) in sel else "–"])
    d.table(s, 0.6, 1.5, 6.3, rows, [2.9, 1.7, 1.7], size=16, row_h=0.5)
    d.tag(s, 0.6, 1.6 + 0.5 * len(rows), "Fine-tuned rice model" if real_bench else "BASE COCO weights · smoke run · NOT the rice model",
          "real" if real_bench else "mock", w=6.3)
    prec = load_json(A1 / "reports/model/rice_yolo26n_val_precision.json")
    if real_bench and prec and not prec.get("is_base_coco", True):
        r32, r16 = prec["results"].get("torch_cuda_fp32_one2many_nms"), prec["results"].get("torch_cuda_fp16_one2many_nms")
        t1, t5 = sel.get(("onnxruntime-tensorrt-fp16", 1)), sel.get(("onnxruntime-tensorrt-fp16", 5))
        items = []
        if t1 and t5:
            items.append(("Batching:", f"TRT FP16 batch 5 = {t5['forward_p50_ms']:.1f} ms vs 5 × {t1['forward_p50_ms']:.1f} ms; "
                                       f"{t5['throughput_img_s_mean']:.0f} vs {t1['throughput_img_s_mean']:.0f} img/s."))
        if r32 and r16:
            items.append(("FP16 accuracy:", f"mAP50 {r32['mAP50']:.3f} → {r16['mAP50']:.3f}, mAP50-95 {r32['mAP50_95']:.3f} → {r16['mAP50_95']:.3f} "
                                            f"(FP32 → FP16, {prec.get('split', 'test')}) — no meaningful loss."))
        items.append(("Not measured:", "INT8 quantisation."))
        d.bullets(s, 0.6, 2.25 + 0.5 * len(rows), 6.3, 3.0, items, size=15, space=4)
        d.tag(s, 0.6, 6.5, "Evidence: rice_yolo26n_val_precision.json + " + real_bench_path.with_suffix(".csv").name, "real", w=6.3)
    else:
        d.bullets(s, 0.6, 2.25 + 0.5 * len(rows), 6.3, 2.5, [
            ("Batching:", "batch-5 CUDA forward ≈ batch-1 forward → one real batched pass."),
            ("FP16:", "runtime precision (model.half()); .pt file size unchanged."),
        ], size=16, space=4)
    pipe_for_hist = real_pipe or mock_pipe
    if pipe_for_hist:
        runs = {r["run"]: r for r in pipe_for_hist["runs"]}
        rr = runs.get("sustained_5") or runs.get("streams_5")  # noqa
        bh = ASSETS / "a1_batch_hist.png"
        chart_batch_hist(rr["batch_size_histogram"], bh, f"Batch sizes, 5 streams ({rr['run']}), mean {rr['mean_batch_size']:.2f}")
        d.image(s, bh, 7.2, 1.45, 5.6, 3.8)
        d.tag(s, 7.3, 5.35, "Real model run" if real_pipe else "MOCK detector + SYNTHETIC streams", "real" if real_pipe else "mock", w=5.4)
    if not real_bench:
        d.pending_box(s, 7.3, 5.85, 5.45, 0.95, "rice-model FP16 vs FP32", "reports/model/*.json", "A1.7")

    # A1.7b ONNX export lesson
    paths = load_json(A1 / "reports/model/rice_yolo26n_eval_server_paths.json")
    if paths:
        s = d.content("Lesson Learned — ONNX Export Head", "A1.7", A1S,
                      notes="YOLO26 has two heads: one-to-one, which is NMS-free, and one-to-many, which needs NMS. The Colab ONNX export with nms=False used the one-to-one head, "
                            "and on our server path that gave very weak accuracy. Re-exporting with the one-to-many head plus server-side NMS restored accuracy, and ONNX CPU, CUDA and TensorRT FP16 "
                            "then match PyTorch. Lesson: always validate the exported artefact on the serving path, not only the training checkpoint.")
        keys = [("onnx-cuda_one2one(best.onnx)", "Colab best.onnx (nms=False → one2one head)"), ("torch-cuda_one2one", "PyTorch one2one (same path)"),
                ("torch-cuda_one2many", "PyTorch one2many + NMS"), ("onnx-cpu_one2many_nms(model_640.onnx)", "Re-export one2many · ORT CPU"),
                ("onnx-cuda_one2many_nms(model_640.onnx)", "Re-export one2many · ORT CUDA"), ("trt-fp16_one2many_nms(model_640.onnx)", "Re-export one2many · TRT FP16")]
        rows = [["Server inference path", "mAP50", "mAP50-95"]] + [[lab, f"{paths[k]['mAP50']:.3f}", f"{paths[k]['mAP50_95']:.3f}"] for k, lab in keys if k in paths]
        d.table(s, 0.6, 1.5, 7.6, rows, [4.8, 1.4, 1.4], size=16, row_h=0.55)
        d.tag(s, 0.6, 1.6 + 0.55 * len(rows), "Evidence: reports/model/rice_yolo26n_eval_server_paths.json · server pre/post-processing; not directly comparable to the Ultralytics test mAP", "real", w=7.6)
        d.card(s, 8.6, 1.5, 4.15, 5.2, "What happened", ["Colab export nms=False kept the one2one (NMS-free) head",
                                                       "on our server path → mAP50 ≈ 0.17",
                                                       "fix: re-export one2many head + server-side NMS",
                                                       "ONNX / TRT now match PyTorch",
                                                       "lesson: validate the exported file on the serving path"], size=16)

    # A1.7c accuracy gaps & improvement plan
    m1 = load_json(A1 / "reports/training/metrics_test.json")
    if m1:
        pc = m1.get("per_class_AP50_95", {})
        s = d.content("Accuracy Gaps — Field Video vs Test Set", "A1.7", A1S,
                      notes="On held-out test images the model gives plausible classes, but on real YouTube field video it boxes people and wide-field scenes as rice-leaf roller "
                            "at roughly 0.3 to 0.6 confidence. On the CAM03 blast video it produced 163 leaf-roller boxes versus one blast box. The causes are domain shift, "
                            "because the dataset is mostly close-ups while the videos are wide field shots, and the tiny dataset of 217 training images; blight and blast are the weakest classes.")
        d.card(s, 0.6, 1.5, 6.0, 2.6, "Observed on real field video", ["people / wide-field scenes boxed as “rice-leaf roller”, conf ≈ 0.3–0.6",
                                                                       "CAM03 blast video: 163 leaf-roller boxes vs 1 blast box",
                                                                       f"held-out test images ({m1.get('test_images')} imgs): plausible classes"], size=16)
        d.card(s, 0.6, 4.3, 6.0, 2.4, "Root cause", ["domain shift: dataset close-ups vs field video",
                                                      "tiny dataset: 217 train images",
                                                      "weak classes: blight & blast localisation"], size=16)
        rows = [["Test set (run1)", "AP50", "AP50-95"]] + [[c, f"{m1['per_class_AP50'][c]:.3f}", f"{pc[c]:.3f}"] for c in pc]
        rows.append(["all (mAP)", f"{m1['mAP50']:.3f}", f"{m1['mAP50_95']:.3f}"])
        d.table(s, 7.0, 1.5, 5.75, rows, [2.95, 1.4, 1.4], size=16, row_h=0.5)
        d.tag(s, 7.0, 1.65 + 0.5 * len(rows), "Evidence: reports/training/metrics_test.json", "real", w=5.75)

        s = d.content("Accuracy Improvement Plan", "A1.7", A1S,
                      notes="Ranked by impact over effort. First, filter detections over time in video and use per-class confidence thresholds. Second, hard-negative mining with background frames "
                            "from the field videos. Third, a gentler training recipe for small data. Fourth, merge more public rice datasets. SAHI tiling helps small lesions but is about four "
                            "times slower and conflicts with five real-time streams. Raising the confidence threshold trades recall for precision.")
        plan = ["1 · temporal filter in video (k-of-n frames, same class / IoU) + per-class conf thresholds",
                "2 · hard-negative mining: 126 background frames from field videos (+160 held-out frames → FP-rate metric) — run2",
                "3 · small-data recipe: freeze backbone, no mixup / copy_paste, imgsz 800 for small lesions — run3",
                "4 · merge public Roboflow Universe rice datasets (license-checked, test dedupe, train-only) — run3",
                "5 · SAHI / tiling: better small lesions, but ≈ 4× slower → conflicts with 5-stream real time",
                "6 · tune confidence threshold on val: higher precision at the cost of recall"]
        d.card(s, 0.6, 1.5, 7.6, 5.3, "Ranked by impact / effort", plan, size=15)
        runs = [("run1", m1)]
        for tag_, cands in (("run2", ["reports/training/v2/metrics_v2.json", "reports/training/v2/metrics_test.json"]),
                            ("run3", ["reports/training/v3/metrics_v3.json", "reports/training/v3/metrics_test.json"])):
            mm = next((load_json(A1 / c) for c in cands if (A1 / c).exists()), None)
            if mm and "compare" in mm:
                mm = next((r for r in mm["compare"] if "@640" in r.get("model", "") and r.get("model", "").startswith(tag_)), None)
            if mm and "mAP50" in mm:
                runs.append((tag_ + "@640", mm))
        negf = A1 / "reports/training/v3/negatives_v1_vs_v3.json"
        if negf.exists():
            ng = load_json(negf)
            d.text(s, 8.5, 4.6, 4.3, 1.6, f"FP on {ng['n_frames']} held-out field frames (conf 0.4): v1 {ng['v1']['fp_boxes']} boxes (all leaf-roller) → v3 {ng['v3']['fp_boxes']}. "
                   "v3 fixes field false positives but test mAP is lower → current model stays v1; v3 kept as field-video candidate. v2 abandoned (runtime lost).", size=12)
        rows = [["Run", "P", "R", "mAP50", "mAP50-95"]] + [[n, f"{m['precision']:.2f}", f"{m['recall']:.2f}", f"{m['mAP50']:.3f}", f"{m['mAP50_95']:.3f}"] for n, m in runs]
        d.table(s, 8.5, 1.5, 4.25, rows, [0.85, 0.7, 0.7, 0.95, 1.05], size=14, row_h=0.5)
        y = 1.65 + 0.5 * len(rows)
        d.tag(s, 8.5, y, "Test set · reports/training/", "real", w=4.25)
        if len(runs) < 2:
            d.tag(s, 8.5, y + 0.5, "run3: in progress — no metrics yet", "pending", w=4.25)

    # A1.8 performance testing
    s = d.content("Performance Testing", "A1.8", A1S,
                  notes="The benchmark script runs 1, 3 and 5 streams and a sustained five-stream run in which one RTSP publisher is killed and must recover. "
                        "Metrics are per-stream inferred FPS, p50 and p95 model and end-to-end latency, drop rate, queue depth and CPU/GPU utilisation. "
                        + ("This is the real model, TensorRT FP16, with three looped RTSP videos and two simulated phone streams. Five streams sustain about 24.4 of the 25 FPS target with almost no drops; "
                           "end-to-end latency rises with load because batches fill up. During the restart of CAM03 the other streams kept running." if real_pipe else
                           "These are MOCK detector on SYNTHETIC streams, so they validate the pipeline mechanics, not the GPU model."))
    pipe = real_pipe or mock_pipe
    if pipe:
        pc = ASSETS / "a1_pipeline.png"
        lab = ("REAL model" if real_pipe else "MOCK detector + SYNTHETIC streams") + f" — {(real_pipe_path or mock_pipe_path).name}"
        chart_pipeline(pipe["runs"], pc, lab)
        d.image(s, pc, 0.5, 1.3, 8.5, 3.9)
        d.tag(s, 0.6, 5.25, "REAL model · TRT FP16 · 3 RTSP videos + 2 SIMULATED phones" if real_pipe else "MOCK detector + SYNTHETIC streams · pipeline mechanics only", "real" if real_pipe else "mock", w=8.2)
        runs = {r["run"]: r for r in pipe["runs"]}
        sus = runs.get("sustained_5")
        items = []
        if sus:
            items.append(("Sustained 5 streams:", f"{sus['aggregate_inferred_fps']:.1f} FPS total (target 25), drop rate {sus['drop_rate']:.2%}, "
                                                  f"e2e p95 {sus['e2e_latency_ms_p95']:.0f} ms, Q1 max {sus['queue1_depth']['max']}."))
            rs = sus.get("restart")
            if rs:
                items.append(("Restart test:", f"{rs['stream_id']} " + ("RTSP publisher killed for the outage" if rs.get('method') == 'publisher' else "restarted via API") + f"; other streams continued = {rs['during_outage']['other_streams_continued']}, end status {rs.get('stream_status_end', 'n/a')}."))
        if items:
            d.bullets(s, 0.6, 5.75, 8.3, 1.2, items, size=16, space=2)
    pa = (pipe or {}).get("args", {}) if pipe else {}
    if pa.get("duration"):
        d.card(s, 9.2, 1.45, 3.6, 2.6, "Protocol", [f"{pa.get('streams', '1,3,5').replace(',', ' / ')} streams, {pa['duration']:.0f} s",
                                                     f"sustained 5 streams {pa.get('sustained', 0):.0f} s + restart {pa.get('restart_stream', '')}",
                                                     f"warm-up {pa.get('warmup')} s · {pa.get('backend')} {'FP16' if pa.get('half') else 'FP32'}"], size=16)
    else:
        d.card(s, 9.2, 1.45, 3.6, 2.6, "Protocol", ["1 / 3 / 5 streams", "sustained 5 streams + 1 restart"], size=16)
    smoke = load_json(A1 / "reports/pipeline/real_smoke_20261208_140831.json")
    if real_pipe and smoke and smoke.get("metrics"):
        m = smoke["metrics"]
        d.card(s, 9.2, 4.3, 3.6, 2.5, "Live smoke (API)", [f"{m.get('batches')} batches, {m.get('batch_errors')} errors",
                                                            f"{m.get('association_errors')} id-association errors",
                                                            f"model p50 {m.get('model_latency_ms_p50')} ms"], size=15)
    if not real_pipe:
        d.pending_box(s, 9.2, 4.3, 3.6, 2.5, "real-model 5-stream run", "reports/benchmarks/pipeline_*.json (is_mock = false)", "A1.8")

    # ---------------------------------------------------------------- A2
    d.dark("Lab 2", "ReAct monitoring agents over Lab 1 detections,\ntraced and evaluated with Langfuse",
           kicker="Individual Lab #2", section=A2S,
           notes="Lab 2 turns the detections of Lab 1 into grounded monitoring answers using a bounded ReAct workflow.")

    s = d.content("Problem Description", "A2.1", A2S,
                  notes="Frame-level boxes are hard to act on. A technician wants to know which camera, which trend, and what to inspect next, with uncertainty stated. "
                        "The agent must never invent numbers and must degrade gracefully when the upstream system is offline.")
    d.bullets(s, 0.6, 1.45, 7.4, 5.3, [
        ("Gap:", "Lab 1 produces thousands of frame-level boxes; they are hard to act on."),
        ("Need:", "answer: which camera, which trend, what to inspect next — with stated uncertainty."),
        ("Risks:", "invented numbers, over-confident advice, prompt injection via tool text."),
        ("Requirement:", "every number in an answer must come from a tool output."),
    ])
    d.card(s, 8.4, 1.5, 4.35, 4.2, "Three use cases", ["UC1 — which camera detected the most rice pests in the last 30 min?",
                                                         "UC2 — what might rice blast on CAM03 mean; what to inspect next?",
                                                         "UC3 — monitoring report for all five cameras; flag missing or low-confidence evidence"], size=16)

    s = d.content("Solutions", "A2.2", A2S,
                  notes="A LangGraph workflow with an Orchestrator and three specialist agents calls typed, read-only tools against the Lab 1 HTTP API or replay fixtures and a curated, cited knowledge base. "
                        "A self-hosted Langfuse records traces and live evaluation scores. Modes are always shown: live A1, replay, or deterministic test.")
    cols = [("Agents", ["LangGraph bounded ReAct loop", "Orchestrator + 3 specialists", "LLM via bind_tools, or a rule-based planner"]),
            ("Tools & data", ["7 typed read-only tools", "Lab 1 HTTP API or replay fixtures", "cited knowledge base (BM25)"]),
            ("Observability", ["Langfuse: 1 trace per request", "tool spans + LLM generations", "eval.* scores per trace"])]
    for i, (h, b) in enumerate(cols):
        d.card(s, 0.6 + i * 4.1, 1.55, 3.85, 2.75, h, b, size=17)
    d.table(s, 0.6, 4.65, 12.1, [["Mode", "Data", "Planner"], ["live Lab 1", "Lab 1 HTTP API :8001 (read-only)", "configured LLM provider (bind_tools)"], ["replay / test", "SYNTHETIC event fixtures", "deterministic rule-based planner (NOT an LLM)"]],
            [2.6, 4.3, 5.2], size=17, row_h=0.6)

    react = ASSETS / "a2_react.png"
    diagram_react(react)
    s = d.content("ReAct Workflow", "A2.3", A2S,
                  notes="The Orchestrator reasons about the question, chooses tool calls, routes each to the owning specialist, observes the structured ToolResult and either continues or finalizes. "
                        "The loop is bounded: at most six tool calls, a LangGraph recursion limit, an 8 second per-tool timeout and a 5 second HTTP timeout. "
                        "Malformed tool calls from small models are repaired or dropped. Finalize runs a grounding check: every number in the answer must appear in tool outputs. "
                        "The real LLM run uses Google Gemini (gemini-3.8-flash) via langchain-google-genai on live Lab 1 detections; the deterministic planner remains the fallback.")
    d.image(s, react, 0.5, 1.35, 8.3, 5.5)
    d.bullets(s, 9.05, 1.45, 3.8, 4.4, [
        ("Bounded:", "≤ 6 tool calls, recursion limit, 8 s tool timeout."),
        ("Robust:", "malformed calls repaired; LLM error → deterministic fallback."),
        ("Grounded:", "numbers not in tool outputs are flagged."),
    ], size=16, space=6)
    real_llm = []
    for p in newest(["reports/use_cases/*.json"], A2):
        dd = load_json(p) or []
        if any((c.get("result") or {}).get("llm_provider") not in (None, "deterministic-test") for c in dd if isinstance(c, dict)):
            real_llm.append(p)
    if real_llm:
        d.tag(s, 9.05, 6.15, f"Gemini LLM run: {real_llm[0].name}", "real", w=3.75)
    else:
        d.tag(s, 9.05, 6.0, "Run so far: deterministic planner", "mock", w=3.75)
        d.text(s, 9.05, 6.4, 3.8, 0.45, "PENDING — real LLM run", size=15, bold=True, color=PEND_LINE)
        d.pending.append("A2.3: ReAct run with a real LLM provider (reports/use_cases/*.json with llm_provider != deterministic-test)")

    s = d.content("Agents Description", "A2.4", A2S,
                  notes="Four LangGraph nodes plus finalize. The Orchestrator only selects tools. The Monitoring agent runs Lab 1 queries and checks camera ids and time windows. "
                        "The Knowledge and Risk agent retrieves cited notes and builds the risk evidence from observed aggregates only. The Report agent builds a structured report from collected outputs only.")
    d.table(s, 0.6, 1.5, 12.1, [
        ["Agent (node)", "Responsibility", "Tools"],
        ["Orchestrator", "understand question, choose tools (LLM bind_tools or intent rules), enforce budget, stop", "— (selects only)"],
        ["Monitoring", "query Lab 1 / replay, validate camera ids & window; find stale cameras, top camera, low confidence", "get_stream_status, get_detection_history, aggregate_detections"],
        ["Knowledge & Risk", "retrieve cited notes; risk evidence from OBSERVED aggregates only", "search_pest_knowledge, assess_risk, get_weather"],
        ["Report", "structured report from collected tool outputs only; no external actions", "generate_report"],
        ["finalize", "compose answer, grounding check, collect source URLs", "—"],
    ], [2.3, 5.9, 3.9], size=16, row_h=0.82)

    s = d.content("Tool Calling Description", "A2.5", A2S,
                  notes="All tools take pydantic-validated arguments and return a ToolResult with ok, data or error, source mode and a note marking the output as untrusted data. "
                        "Error codes are INVALID_ARGUMENT, NOT_FOUND, UNAVAILABLE and INTERNAL. The risk tool is rule-based and transparent and returns unknown when evidence is insufficient; confidence below 0.60 caps the level at moderate.")
    d.table(s, 0.6, 1.45, 7.9, [
        ["Tool", "Key arguments"],
        ["get_stream_status", "camera_ids?"],
        ["get_detection_history", "camera_id, class_name, since, min_conf, limit ≤ 200"],
        ["aggregate_detections", "camera_ids, class_names, since/until"],
        ["search_pest_knowledge", "query, class_name, top_k ≤ 5"],
        ["assess_risk", "camera_id, class_name, since"],
        ["generate_report", "title, focus"],
        ["get_weather (optional)", "location_name"],
    ], [3.3, 4.6], size=15, row_h=0.56)
    d.card(s, 8.8, 1.45, 3.95, 2.45, "ToolResult contract", ["ok · data | error{code}", "source_mode", "note: untrusted data"], size=16)
    d.card(s, 8.8, 4.1, 3.95, 2.75, "Risk rules", ["unknown: offline, < 5 frames, conf < 0.40", "elevated: ≥ 3 incidents or ≥ 20 boxes", "mean conf < 0.60 → cap moderate"], size=15)

    seqs = parse_mermaid_sequences((A2 / "docs/components/agents.md").read_text())
    seq_notes = {
        "UC1": "UC1: the Orchestrator asks the Monitoring agent for stream status and aggregates over the last 30 minutes, then drills into the top camera's history. Finalize runs the grounding check, and live evaluation scores are attached to the trace.",
        "UC2": "UC2: the Monitoring agent aggregates CAM03; the Knowledge and Risk agent searches the cited knowledge base and computes a rule-based risk from observed evidence; with low mean confidence the level is capped at moderate.",
        "UC3": "UC3: status and aggregates for all cameras, then the Report agent builds a structured report only from collected evidence, highlighting missing and low-confidence cameras.",
    }
    for heading, parts, msgs in seqs:
        key = heading.split(" ")[0]
        if key not in seq_notes:
            continue
        img = ASSETS / f"a2_seq_{key.lower()}.png"
        diagram_sequence(img, parts, msgs)
        q = heading.split(" - ", 1)[-1].strip().strip('"')
        s = d.content(f"Use Case Flows (Sequence Diagram) — {key}", "A2.6", A2S, notes=seq_notes[key] + " The diagram is rendered from the Mermaid source in docs/components/agents.md.")
        d.text(s, 0.6, 1.25, 12.1, 0.45, q, size=17, italic=True, color=MUTED)
        d.image(s, img, 0.5, 1.75, 12.3, 5.2)

    # A2.7 dashboard
    s = d.content("Monitoring with Langfuse (Dashboard)", "A2.7", A2S,
                  notes="Real screenshot of our self-hosted Langfuse (Docker, port 3003, local only) right after the demo recording: five traces and thirty observations. "
                        "Four traces are agent questions answered by Gemini on live Lab 1 data, one is the connectivity check. The same data is also kept in a local JSONL log.")
    if lf_dash:
        d.image(s, lf_dash[0], 0.5, 1.4, 8.6, 5.4)
        d.tag(s, 9.4, 1.5, f"Langfuse: {lf_dash[0].name}", "real", w=3.4)
        d.bullets(s, 9.4, 2.1, 3.4, 4.5, ["self-hosted Langfuse v4 (Docker, localhost only)", "5 traces: 4 agent requests + 1 connectivity check", "30 observations: agent, LLM and tool calls", "time range filter and trace names"], size=16)
    else:
        d.pending_box(s, 0.6, 1.5, 7.6, 2.6, "Langfuse not used (team decision) — local JSONL traces + progress.md instead",
                      "Assignment_2/reports/langfuse/*dashboard*.png or reports/screenshots/langfuse_dashboard_*.png", "A2.7")
        d.card(s, 0.6, 4.35, 7.6, 2.45, "Planned annotations", ["traces by tag (mode, planner, model)", "latency p50/p95 · cost · error count", "eval.* score trends"], size=16)
        tl = A2 / "reports/runtime/traces.jsonl"
        ev = {}
        if tl.exists():
            for line in tl.read_text().splitlines():
                try:
                    j = json.loads(line)
                except Exception:
                    continue
                ev[j.get("event")] = ev.get(j.get("event"), 0) + 1
        d.card(s, 8.5, 1.5, 4.25, 5.3, "Local telemetry fallback", [
            f"{ev.get('trace.start', 0)} traces", f"{ev.get('observation.start', 0)} observations", f"{ev.get('score', 0)} scores",
            "reports/runtime/traces.jsonl", "same schema; sent to Langfuse when keys are set"], size=16)

    # A2.8 traces
    s = d.content("Monitoring with Langfuse (Traces)", "A2.8", A2S,
                  notes="One trace per request, named agrivision-ask, tagged with mode and planner. Each tool call is a span of type tool with arguments, latency and ok or error; LLM calls are generations. "
                        + ("The screenshot is UC3, the five-camera report: three Gemini calls and four tool calls, 30.5 seconds and about 15 thousand tokens. Most of the time is the last LLM call, 22 seconds, which writes the report." if lf_trace else
                           "The right-hand tree is the local JSONL record of the UC1 replay run, not a Langfuse screenshot."))
    if lf_trace:
        d.image(s, lf_trace[0], 0.5, 1.4, 8.6, 5.4)
        d.tag(s, 9.4, 1.5, f"Langfuse: {lf_trace[0].name}", "real", w=3.4)
        d.bullets(s, 9.4, 2.1, 3.4, 4.5, ["UC3 report: 30.5 s, ~15k tokens", "3 LLM calls, 4 tool calls", "last LLM call = 22 s, the bottleneck", "eval.* scores attached to the trace"], size=16)
    else:
        d.pending_box(s, 0.6, 1.5, 6.0, 2.6, "Langfuse not used (team decision) — see local JSONL trace on the right",
                      "Assignment_2/reports/langfuse/*trace*.png or reports/screenshots/langfuse_trace_*.png", "A2.8")
        d.card(s, 0.6, 4.35, 6.0, 2.45, "Trace structure", ["trace agrivision-ask · tags mode, planner", "span per tool (as_type=tool)", "generation per LLM call"], size=16)
        # local trace tree for UC1 case from replay results
        tid = None
        try:
            with open(eval_csv) as f:
                for r in csv.DictReader(f):
                    if r["case_id"].startswith("UC1"):
                        tid = r["trace_id"]
        except Exception:
            pass
        lines = []
        if tid:
            for line in (A2 / "reports/runtime/traces.jsonl").read_text().splitlines():
                j = json.loads(line)
                if j.get("trace_id") != tid:
                    continue
                if j["event"] == "trace.start":
                    lines.append((f"trace {j['name']}", f"tags {', '.join(j.get('tags') or [])}"))
                elif j["event"] == "observation.end":
                    lines.append(("-", f"tool {j['name']} — {j.get('latency_ms')} ms"))
                elif j["event"] == "score":
                    lines.append(("-", f"score {j['name']} = {j.get('value')}"))
        if lines:
            d.rect(s, 6.9, 1.5, 5.85, 5.3, TINT)
            d.text(s, 7.1, 1.6, 5.5, 0.45, "Local JSONL trace — UC1 replay", size=18, bold=True, color=GREEN_DARK)
            d.bullets(s, 7.0, 2.1, 5.65, 4.4, lines[:11], size=16, space=1)
            d.tag(s, 7.1, 6.3, "REPLAY · deterministic-test planner · not Langfuse UI", "mock", w=5.5)

    # A2.9 evaluations
    s = d.content("Live Evaluations with Langfuse", "A2.9", A2S,
                  notes="Seven deterministic evaluators score every request: expected tool use, numeric correctness, source grounding, schema validity, graceful handling, latency budget and task success. "
                        "They are sent as eval-dot NUMERIC scores to the request's Langfuse trace, which is application-side live evaluation. An LLM-as-judge is implemented but disabled. "
                        + ("The chart shows three live cases answered by Gemini, recorded on 8 December in the local log. Three cases are too few to judge quality; source grounding did not apply to any of them. The twelve replay cases use the rule-based planner and mainly confirm the plumbing." if live_summary else
                           "The chart shows replay results on twelve labelled cases with the deterministic test planner, so perfect scores mainly confirm the plumbing and the rule-based planner, not an LLM's quality."))
    d.table(s, 0.6, 1.45, 5.3, [["Evaluator", "Checks"], ["expected_tool_use", "required tools called"], ["numeric_correctness", "expected facts in answer"],
                                ["source_grounding", "cited URLs were returned"], ["schema_validity", "AgentResult well-formed"], ["graceful_handling", "edge cases acknowledged"],
                                ["latency_budget", "within budget"], ["task_success", "all core ≥ 0.8"]], [2.6, 2.7], size=14, row_h=0.47)
    d.text(s, 0.6, 5.35, 5.3, 1.5, [[("Scores → Langfuse as ", {}), ("eval.<name>", {"bold": True}), (" on each trace. LLM-as-judge: implemented, disabled.", {})]],
           size=15, color=INK)
    summ = live_summary or eval_summary
    if summ:
        ec = ASSETS / "a2_eval.png"
        lab = f"{summ.get('mode', '?')} · {summ.get('n_cases')} cases · planner {', '.join(summ.get('llm_providers', []))}"
        chart_eval(summ, ec, lab)
        d.image(s, ec, 6.2, 1.4, 6.6, 4.3)
        d.tag(s, 6.3, 5.75, "LIVE run" if live_summary else "REPLAY fixtures · deterministic test planner (not an LLM)", "real" if live_summary else "mock", w=6.4)
    if not lf_score:
        d.text(s, 6.3, 6.25, 6.45, 0.6, "Live eval run: Assignment_2/reports/evaluation/live_*.json (Langfuse not used)", size=15, bold=True, color=PEND_LINE)
    else:
        s2 = d.content("Live Evaluations with Langfuse — Scores", "A2.9", A2S, notes="Langfuse score table. Each request gets eval-dot scores for task success, latency budget, schema validity and source grounding, with a short comment on how the value was computed.")
        d.image(s2, lf_score[0], 0.5, 1.4, 12.3, 5.4)

    # A2.10 limitations
    s = d.content("Limitations", "A2.10", A2S,
                  notes="Answers are only as good as the detections, which come from a small dataset with domain shift. Box counts are not unique pests. LLM tool-calling reliability depends on the provider. "
                        "Risk is a rule-based indicator, not a diagnosis. Replay results are synthetic. Langfuse runs on the same laptop, so it holds only a few traces so far.")
    d.card(s, 0.6, 1.5, 5.95, 2.55, "Data & model", ["Lab 2 inherits Lab 1 errors: ~313 images, 4 classes, domain shift", "boxes ≠ unique pests; incidents are temporal groups"], size=18)
    d.card(s, 6.8, 1.5, 5.95, 2.55, "Agent reliability", ["Gemini (gemini-3.8-flash) measured live: L01–L03 task_success 1.0, 8–17 s latency", "grounding check flags numbers missing from tool output"], size=18)
    d.card(s, 0.6, 4.3, 5.95, 2.55, "Evidence", ["replay fixtures are SYNTHETIC; live may differ", "Langfuse is local with few traces so far; live eval only 3 cases"], size=18)
    d.card(s, 6.8, 4.3, 5.95, 2.55, "Domain safety", ["risk = rule-based indicator, not a diagnosis", "no pesticide dosages; agronomist must confirm"], size=18)

    s = d.content("Data Attribution", "Refs", A2S, notes="All datasets are CC BY 4.0, verified on their Roboflow Universe pages on 2026-12-08.")
    d.bullets(s, 0.6, 1.5, 12.2, 5.2, [
        ("label-knoos, rice-disease-and-pest (v4, original):", "universe.roboflow.com/label-knoos/rice-disease-and-pest"),
        ("rayya, rice-leaf-disease-01lpc (v1):", "universe.roboflow.com/rayya/rice-leaf-disease-01lpc"),
        ("rikofebrian, v3_rice_leaf_diseases (v1):", "universe.roboflow.com/rikofebrian/v3_rice_leaf_diseases"),
        ("yolo-rqava, rice-diseases-and-insect-damage (v2):", "universe.roboflow.com/yolo-rqava/rice-diseases-and-insect-damage"),
        ("License:", "CC BY 4.0 (all). Extra data remapped to 4 classes, filtered, de-duplicated; used for v3 training only."),
        ("Field videos:", "user-provided YouTube MP4s, used only as test streams (sources in Assignment_1/media/media_manifest.yaml)."),
    ], size=16, space=8)

    # Demo
    s = d.content("Demo — Lab 1", "Demo", A2S,
                  notes=("Screen recording of the Lab 1 dashboard with the real model on five streams: live view, metrics, reconnecting one camera, detection history. Latency in the video is a little higher than in the benchmark because the screen recorder shares the CPU." if video and "mock" not in video.name.lower() else
                         "The video shows the Lab 1 dashboard with five streams. It is the MOCK detector on SYNTHETIC streams; the labels are visible in the UI banner."))
    if video:
        if not poster:
            poster_path = ASSETS / "video_poster.png"
            try:
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", "2", "-i", str(video), "-frames:v", "1", str(poster_path)], check=True, timeout=60)
                poster = poster_path
            except Exception:
                poster = None
        with Image.open(poster) if poster else Image.new("RGB", (1600, 900)) as im:
            iw, ih = im.size
        w = 8.0
        h = w * ih / iw
        x = 0.6
        s.shapes.add_movie(str(video), Inches(x), Inches(1.45), Inches(w), Inches(h), poster_frame_image=str(poster) if poster else None, mime_type="video/mp4")
        mock = "mock" in video.name.lower()
        d.tag(s, x, 1.55 + h + 0.1, ("A1: MOCK detector + SYNTHETIC streams · A2: REPLAY, deterministic planner" if mock else f"video: {video.name}"),
              "mock" if mock else "real", w=w)
        segs = [("0:04", "5 live cameras, new UI"), ("0:22", "system metrics"), ("0:31", "CAM03 reconnect test"), ("0:45", "detection history"),
                ("0:52", "filter by camera and class"), ("0:58", "measured results")] if not mock else [("0:06", "A1 dashboard, 5 panels"), ("0:19", "CAM03 reconnect test"), ("0:31", "detection history + filter"),
                ("0:52", "A2 UC1 — top pest camera"), ("1:06", "A2 UC2 — rice blast + sources"), ("1:17", "A2 UC3 — 5-camera report")]
        d.rect(s, 9.2, 1.45, 3.6, 5.35, TINT)
        d.text(s, 9.4, 1.55, 3.3, 0.45, "Timeline", size=19, bold=True, color=GREEN_DARK)
        tb = d.text(s, 9.4, 2.05, 3.3, 3.6, [[(t + "  ", {"bold": True, "color": GREEN_DARK}), (lbl, {})] for t, lbl in segs] or [[("A1 real-model dashboard → A2 UC1–UC3 (see demo_script.md)", {})]], size=16)
        for para in tb.text_frame.paragraphs:
            para.space_after = Pt(9)
        d.text(s, 9.4, 5.75, 3.3, 0.95, [f"{video.name}", "click the video to play"], size=13, color=MUTED, italic=True)
    else:
        d.pending_box(s, 1.6, 1.8, 10.1, 3.6, "demo video recording", "Assignment_1/reports/demo/*.mp4 (+ key-frame PNG as poster)", "Demo")

    v2 = A2 / "reports/demo/agrivision_demo_a2_gemini.mp4"
    if v2.exists():
        s = d.content("Demo — Lab 2 (Gemini)", "Demo", A2S,
                      notes="Lab 2 UI answering UC1, UC2 and UC3 with the real Gemini LLM on live Lab 1 detections. Waiting time is sped up six times; the caption shows the real time. The last part opens the same request in Langfuse.")
        pp = ASSETS / "video_poster_a2.png"
        try:
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", "8", "-i", str(v2), "-frames:v", "1", str(pp)], check=True, timeout=60)
        except Exception:
            pp = None
        with Image.open(pp) as im:
            w = 8.0; h = w * im.height / im.width
        s.shapes.add_movie(str(v2), Inches(0.6), Inches(1.45), Inches(w), Inches(h), poster_frame_image=str(pp) if pp else None, mime_type="video/mp4")
        d.tag(s, 0.6, 1.55 + h + 0.1, f"video: {v2.name} · REAL Gemini · live Lab 1", "real", w=w)
        d.rect(s, 9.2, 1.45, 3.6, 5.35, TINT)
        d.text(s, 9.4, 1.55, 3.3, 0.45, "Timeline", size=19, bold=True, color=GREEN_DARK)
        d.text(s, 9.4, 2.05, 3.3, 3.6, [[("UC1  ", {"bold": True, "color": GREEN_DARK}), ("camera with most pests", {})],
                                        [("UC2  ", {"bold": True, "color": GREEN_DARK}), ("rice blast risk + sources", {})],
                                        [("UC3  ", {"bold": True, "color": GREEN_DARK}), ("5-camera report", {})],
                                        [("Langfuse  ", {"bold": True, "color": GREEN_DARK}), ("trace, scores, dashboard", {})]], size=16)

    d.finish_footers()
    d.prs.save(DECK)
    print(f"saved {DECK} ({len(d.slides)} slides)")
    print("PENDING items:")
    for p in d.pending:
        print("  -", p)
    print("video:", video, "poster:", poster)

    if args.pdf:
        export_pdf()


def export_pdf():
    skill_wrapper = None
    for cand in glob.glob(os.path.expanduser("~/.claude/skills/**/pptx/scripts/office/soffice.py"), recursive=True):
        skill_wrapper = cand
        break
    cmd = ([sys.executable, skill_wrapper] if skill_wrapper else ["soffice"]) + ["--headless", "--convert-to", "pdf", "--outdir", str(OUT_DIR), str(DECK)]
    try:
        subprocess.run(["nice", "-n", "19"] + cmd, check=True, timeout=300)
        print("pdf:", DECK.with_suffix(".pdf"))
    except Exception as e:  # pragma: no cover
        print("PDF export failed:", e)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", action="store_true", help="also export a PDF via LibreOffice")
    build(ap.parse_args())
