# Streaming infra (MediaMTX v1.22.1 + FFmpeg) — see docs/components/streaming.md for the full guide

```bash
scripts/setup_mediamtx.sh                 # official binary -> infra/bin/mediamtx (sha256-verified, idempotent)
SERVER_HOST=<server-ip-or-dns> scripts/gen_certs.sh   # self-signed cert, SAN 127.0.0.1, localhost, $SERVER_HOST
scripts/make_test_media.sh                # media/synthetic_av{1..5}.mp4 (labeled SYNTHETIC), 1280x720@15
scripts/start_streams.sh --synthetic --simulate-phones   # localhost only
scripts/start_streams.sh --lan            # bind 0.0.0.0 for phones (AGRI_STREAM_LAN=1 equivalent)
uv run python scripts/stream_health.py    # ffprobe av1..av3, phone1, phone2
scripts/stop_streams.sh
```
Ports: RTSP 8554/tcp (+8000-8001/udp RTP), HLS 8888, WebRTC/WHIP HTTPS 8889/tcp + 8189/udp ICE.
Publish defaults: `STREAM_FPS=15`, `STREAM_SIZE=1280x720` (override with `--fps/--size`, `0` = keep source).
