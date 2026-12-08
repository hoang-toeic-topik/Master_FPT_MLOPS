# Component: Streaming / ingestion (Agent S)

## Flow
MP4 (AV1-AV3, looped) --ffmpeg -re -stream_loop -1--> MediaMTX rtsp://HOST:8554/av1..3
Phone browser (WebRTC/WHIP) or RTSP app --> MediaMTX phone1/phone2
MediaMTX --RTSP/TCP--> `StreamReceiver` (one thread per stream) --FramePacket--> `sink()` (pipeline Queue 1)

## Code
- `src/streaming/config.py` — `load_streams(path, simulate_phones=, local_files=, synthetic=)` -> `StreamsConfig`.
  `${VAR:-default}` expansion (e.g. `MEDIAMTX_HOST`); no hard-coded IPs. `local_files=True` = file:// mode (no MediaMTX).
- `src/streaming/receiver.py` — `StreamReceiver(cfg, sink)`: OpenCV CAP_FFMPEG with
  `OPENCV_FFMPEG_CAPTURE_OPTIONS=rtsp_transport;tcp|fflags;nobuffer|flags;low_delay`, reads every frame
  (no stale buffer), samples at `infer_fps`, resizes to `resize_width` (aspect kept, original size recorded),
  monotonic `frame_id`, UTC `captured_at`, `monotonic_ts`. Reconnect with exponential backoff
  (`reconnect_seconds` .. 30 s), never raises, `stop()` joins promptly. `.status` dict:
  status online/offline/reconnecting/stopped, last_capture_at, frames_received, frames_sampled,
  frames_dropped (sink returned False), reconnects, last_error. Helpers `start_receivers/stop_receivers`.

## Running (host configurable)
MediaMTX + publishers can run on this laptop or another host; set `MEDIAMTX_HOST` for the pipeline.
```bash
scripts/setup_mediamtx.sh && SERVER_HOST=$(hostname -I | awk '{print $1}') scripts/gen_certs.sh
scripts/make_test_media.sh            # or place authorized MP4s per media/media_manifest.yaml
scripts/start_streams.sh --synthetic --simulate-phones [--lan] [--fps 15 --size 1280x720]
uv run python scripts/stream_health.py && scripts/stop_streams.sh
```
Defaults: 720p @ 15 fps publish, `resize_width: 1280`, `infer_fps: 5` per stream (target ~5 inferred FPS/stream).
FFmpeg publishers run with `nice -n 10` and libx264 ultrafast/zerolatency. Default bind is 127.0.0.1;
`--lan` exposes ports — restrict with ufw. Phones: web/phone/README.md.

## Media
See media/media_manifest.yaml. AV1/AV2 candidates are standard-license YouTube videos (not downloaded,
pending user-authorized MP4). AV3: CC BY candidate found (spcboZhFnbo), download deferred. Synthetic media
is labeled on-frame and only for functional/stress tests.

## Status
Unit tests: tests/test_streaming_*.py (local files only). MediaMTX end-to-end smoke and phone publishing: NOT RUN yet.
