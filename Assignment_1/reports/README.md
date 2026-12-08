# Assignment 1 — reports/

Every file here is produced by a script; none is hand-edited. Always check the label inside each file
(`is_mock`, `is_base_coco`, `synthetic`) before quoting a number.

| Folder | Producer | Content |
|---|---|---|
| `env/` | `scripts/collect_env.sh` (`make collect-env`) | host CPU/RAM/disk/GPU/runtime versions |
| `model/` | `scripts/benchmark_model.py` (`make benchmark-model`) | in-process model latency/throughput per runtime and batch (raw JSON + CSV) |
| `benchmarks/` | `scripts/benchmark_pipeline.py` (`make benchmark-pipeline`) | 1/3/5-stream and sustained-run pipeline metrics; raw samples + summary CSV |
| `figures/` | `scripts/plot_benchmarks.py` (`make plots`) | PNG charts; footer names the source file and MOCK/BASE labels |
| `pipeline/` | pipeline smoke runs (Agent U) | API/stream/metrics snapshots and dashboard screenshots |
| `streaming/` | streaming checks (Agent S) | publisher/RTSP health |
| `tests/` | `make test` | full pytest logs `pytest_<timestamp>.txt` |

Current contents (2026-12-07): only BASE-weights smoke benchmarks and MOCK/SYNTHETIC pipeline runs. No fine-tuned
model results yet — see `docs/REQUIREMENTS.md`.
