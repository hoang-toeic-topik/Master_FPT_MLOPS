#!/usr/bin/env python
"""Charts (PNG) from RAW benchmark results; never from typed-in numbers.

Inputs (latest file of each kind by default, or explicit paths):
  * model benchmarks  : reports/model/*.json      (scripts/benchmark_model.py, Agent M; key "rows")
  * pipeline benchmarks: reports/benchmarks/pipeline_*.json (scripts/benchmark_pipeline.py; key "runs")
Outputs: reports/figures/<source-stem>_<chart>.png. Each figure states its source file and labels MOCK / base-COCO
(non-fine-tuned) results so they cannot be confused with the fine-tuned AgriVision model.

Usage: uv run python scripts/plot_benchmarks.py [--model FILE ...] [--pipeline FILE ...] [--all]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"


def latest(pattern: str, n_all: bool) -> list[Path]:
    files = sorted((ROOT / "reports").glob(pattern), key=lambda p: p.stat().st_mtime)
    return files if n_all else files[-1:]


def _note(fig, src: Path, label: str):
    fig.text(0.01, 0.005, f"source: {src.relative_to(ROOT) if src.is_relative_to(ROOT) else src}  {label}",
             fontsize=7, color="#555")


def model_label(d: dict) -> str:
    env = d.get("env", {})
    parts = []
    if env.get("is_base_coco"):
        parts.append("BASE COCO yolo26n (NOT fine-tuned)")
    if env.get("model_id"):
        parts.append(f"model={env['model_id']}")
    if env.get("cuda"):
        parts.append(f"gpu={env['cuda']}")
    return " | ".join(parts)


def plot_model(path: Path) -> list[Path]:
    d = json.loads(path.read_text())
    rows = d.get("rows") or []
    if not rows:
        print(f"[plot] skip {path}: no rows")
        return []
    label = model_label(d)
    out = []
    multi_sz = len({r.get("imgsz") for r in rows}) > 1

    def key(r):
        k = r["config"] + (f"-{r['label']}" if r.get("label") else "")
        return k + (f"@{r.get('imgsz')}" if multi_sz else "")

    configs = list(dict.fromkeys(key(r) for r in rows))
    batches = sorted({r["batch"] for r in rows})
    by = {(key(r), r["batch"]): r for r in rows}
    w = 0.8 / max(1, len(batches))
    for metric, ylabel, fname in (("e2e_p50_ms", "e2e latency p50 per batch (ms)", "latency"),
                                  ("throughput_img_s_mean", "throughput (images/s)", "throughput")):
        fig, ax = plt.subplots(figsize=(max(6, 1.3 * len(configs)), 4))
        for i, b in enumerate(batches):
            xs = [j + i * w for j in range(len(configs))]
            ys = [by.get((c, b), {}).get(metric) or 0 for c in configs]
            bars = ax.bar(xs, ys, w, label=f"batch {b}")
            if metric == "e2e_p50_ms":
                p95 = [by.get((c, b), {}).get("e2e_p95_ms") for c in configs]
                ax.errorbar(xs, ys, yerr=[[0] * len(ys), [max(0, (p or 0) - y) for p, y in zip(p95, ys)]],
                            fmt="none", ecolor="#333", capsize=3, lw=0.8)
            ax.bar_label(bars, fmt="%.1f", fontsize=7)
        ax.set_xticks([j + w * (len(batches) - 1) / 2 for j in range(len(configs))], configs, rotation=20, fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_title(f"Model benchmark: {ylabel}" + (" (whisker = p95)" if metric == "e2e_p50_ms" else ""), fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        _note(fig, path, label)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        p = FIG / f"{path.stem}_{fname}.png"
        fig.savefig(p, dpi=130)
        plt.close(fig)
        out.append(p)
    return out


def plot_pipeline(path: Path) -> list[Path]:
    d = json.loads(path.read_text())
    runs = d.get("runs") or []
    if not runs:
        print(f"[plot] skip {path}: no runs")
        return []
    mock = any(r.get("is_mock") for r in runs)
    label = "MOCK detector - pipeline mechanics only, NOT model performance" if mock else \
        f"backend={runs[0].get('backend')} device={runs[0].get('device')} fp16={runs[0].get('half')}"
    if any(r.get("synthetic") for r in runs):
        label += " | SYNTHETIC media"
    out = []
    cmp = [r for r in runs if r["run"].startswith("streams_")]
    if cmp:
        ns = [r["streams"] for r in cmp]
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
        a1.plot(ns, [r["aggregate_inferred_fps"] for r in cmp], "o-", label="aggregate inferred FPS")
        for n, r in zip(ns, cmp):
            a1.scatter([n] * len(r["per_stream"]), [v["inferred_fps"] for v in r["per_stream"].values()],
                       s=12, color="#999", zorder=3)
        a1.plot(ns, [5 * n for n in ns], "--", color="#bbb", label="target 5 FPS x streams")
        a1.set_xlabel("simultaneous streams"); a1.set_ylabel("inferred FPS"); a1.set_xticks(ns)
        a1.legend(fontsize=8); a1.grid(alpha=0.3); a1.set_title("Throughput (grey dots = per stream)", fontsize=10)
        for k, st in (("e2e_latency_ms", "-"), ("model_latency_ms", ":")):
            a2.plot(ns, [r[f"{k}_p50"] for r in cmp], "o" + st, label=f"{k.split('_')[0]} p50")
            a2.plot(ns, [r[f"{k}_p95"] for r in cmp], "s" + st, label=f"{k.split('_')[0]} p95")
        a2.set_xlabel("simultaneous streams"); a2.set_ylabel("ms"); a2.set_xticks(ns)
        a2.legend(fontsize=8); a2.grid(alpha=0.3); a2.set_title("Latency", fontsize=10)
        _note(fig, path, label)
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        p = FIG / f"{path.stem}_streams.png"
        fig.savefig(p, dpi=130); plt.close(fig); out.append(p)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    w = 0.8 / len(runs)
    for i, r in enumerate(runs):
        h = {int(k): v for k, v in (r.get("batch_size_histogram") or {}).items()}
        tot = sum(h.values()) or 1
        ax.bar([b + i * w - 0.4 + w / 2 for b in h], [v / tot for v in h.values()], w, label=r["run"])
    ax.set_xlabel("batch size"); ax.set_ylabel("fraction of batches"); ax.set_xticks(range(1, 6))
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3); ax.set_title("Observed micro-batch size distribution", fontsize=10)
    _note(fig, path, label)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    p = FIG / f"{path.stem}_batches.png"
    fig.savefig(p, dpi=130); plt.close(fig); out.append(p)
    sus = next((r for r in runs if r["run"].startswith("sustained") and "sustained_5" in d.get("raw", {})), None)
    if sus:
        raw = d["raw"][sus["run"]]
        t0 = raw[0]["t"]
        fig, ax = plt.subplots(figsize=(8, 3.6))
        series = defaultdict(list)
        for a, b in zip(raw, raw[1:]):
            dt = max(b["t"] - a["t"], 1e-6)
            pa = {s["stream_id"]: s["frames_inferred"] for s in a["streams"]}
            for s in b["streams"]:
                series[s["stream_id"]].append((b["t"] - t0, (s["frames_inferred"] - pa.get(s["stream_id"], 0)) / dt))
        for sid, pts in sorted(series.items()):
            ax.plot([x for x, _ in pts], [y for _, y in pts], label=sid, lw=1)
        rs = sus.get("restart") or {}
        ax.set_title(f"Sustained 5-stream run; restart of {rs.get('stream_id')} via {rs.get('method')} at ~1/3", fontsize=10)
        ax.set_xlabel("seconds"); ax.set_ylabel("inferred FPS (per interval)")
        ax.legend(fontsize=8, ncol=5); ax.grid(alpha=0.3)
        _note(fig, path, label)
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        p = FIG / f"{path.stem}_sustained.png"
        fig.savefig(p, dpi=130); plt.close(fig); out.append(p)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", nargs="*", type=Path)
    ap.add_argument("--pipeline", nargs="*", type=Path)
    ap.add_argument("--all", action="store_true", help="plot every result file, not just the latest of each kind")
    a = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    models = a.model if a.model is not None else latest("model/*.json", a.all)
    pipes = a.pipeline if a.pipeline is not None else latest("benchmarks/pipeline_*.json", a.all)
    written = []
    for p in models:
        written += plot_model(p)
    for p in pipes:
        written += plot_pipeline(p)
    for p in written:
        print(f"[plot] wrote {p}")
    if not written:
        print("[plot] no raw benchmark files found (run make benchmark-model / benchmark-pipeline first)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
