# Phone publishing (AV4 / AV5) — STATUS: NOT VALIDATED WITH REAL PHONES (pending)

Uses MediaMTX's built-in WebRTC publish page; no custom page needed. `<HOST>` = server IP/DNS
(`$SERVER_HOST`; the cert SAN must contain it — regenerate with `FORCE=1 SERVER_HOST=<HOST> scripts/gen_certs.sh`).

1. On the server: `scripts/start_streams.sh --lan` (binds 0.0.0.0).
2. Firewall (LAN subnet only, never the internet), e.g. `sudo ufw allow from 192.168.0.0/16 to any port 8889 proto tcp`
   and `sudo ufw allow from 192.168.0.0/16 to any port 8189 proto udp` (+ `8554/tcp` for RTSP apps). Adjust the subnet.
3. Phone (same Wi-Fi), browser:
   - AV4: `https://<HOST>:8889/phone1/publish`
   - AV5: `https://<HOST>:8889/phone2/publish`
   - WHIP endpoint for WHIP clients (e.g. OBS): `https://<HOST>:8889/phone1/whip`, `.../phone2/whip`
4. Self-signed cert trust: open the URL, accept the warning ("Advanced -> Proceed") — getUserMedia then works
   because the page is HTTPS. For a cleaner setup install `infra/certs/server.crt` as a user CA on the phone
   (Android: Settings > Security > Install certificate > CA; iOS: AirDrop the .crt, install profile, then
   Settings > General > About > Certificate Trust Settings > enable). Browser security is never disabled.
5. Alternative — RTSP phone app (e.g. "RTSP Camera"/Larix Broadcaster): publish to `rtsp://<HOST>:8554/phone1` (or phone2), TCP.
6. Verify: `MEDIAMTX_HOST=<HOST> uv run python scripts/stream_health.py --paths phone1,phone2`.

Without phones: `scripts/start_streams.sh --simulate-phones` publishes fallback media to phone1/phone2 and
`load_streams(simulate_phones=True)` labels CAM04/CAM05 `source_mode: simulated`.
