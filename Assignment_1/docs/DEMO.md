# Assignment 1 — Demo script (~8 minutes)

Rule: say aloud which mode is on screen. MOCK = deterministic fake detector; SIMULATED = real model on looped files;
REAL = real model on phone cameras. Never present MOCK boxes as detections.

## 0. Before the session
```bash
cd /home/hello/project/master/MLOPS/Assignment_1
make setup && make test            # keep the newest reports/tests/pytest_*.txt
make collect-env                   # reports/env/
make import-model MODEL_DIR=/abs/path/to/bundle   # once real weights exist
```

## 1. Main flow (real model, simulated + phone streams)
1. `make streams-start` (add `STREAM_ARGS="--simulate-phones"` if phones are unavailable — then AV4/AV5 are SIMULATED).
2. `make demo` → open http://127.0.0.1:8001/ ; point out mode badge, five panels, per-stream FPS, e2e latency, queue depths, batch size, GPU/VRAM.
3. Phones (optional): set `AGRI_STREAM_LAN=1`, `SERVER_HOST=<laptop LAN IP>`, restart streams, open the phone publishing page shown on the dashboard over HTTPS; accept the local certificate only for this LAN demo.
4. Detection history: filter by CAM03 + class + last 10 min; explain frame detections vs incidents.
5. Resilience: `bash scripts/stop_streams.sh` for one publisher (or disconnect a phone) → that panel goes `reconnecting`, the other four keep running; restart it.
6. API for A2: `curl -s 'http://127.0.0.1:8001/api/v1/detections?limit=3' | python -m json.tool`.
7. Benchmarks: show `reports/figures/*.png` and raw `reports/benchmarks/*.json` (only those actually produced).

## 2. Fallback — clearly SIMULATED/MOCK
If real weights or media are unavailable: `make demo-mock` (synthetic media `media/synthetic_av*.mp4`, MOCK detector).
State explicitly: "This is a functional pipeline demonstration with a mock detector; boxes are not model predictions."

## 3. Shutdown
`make stop` (stops model server, pipeline/API, MediaMTX and publishers). `make logs` for troubleshooting.
