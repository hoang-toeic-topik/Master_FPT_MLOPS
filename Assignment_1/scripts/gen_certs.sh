#!/usr/bin/env bash
# Self-signed TLS cert for MediaMTX WebRTC (HTTPS) with SAN 127.0.0.1, localhost and the LAN IP.
# Usage: scripts/gen_certs.sh [HOST_IP]  (default: $SERVER_HOST, else first IP of `hostname -I`). FORCE=1 to regenerate.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DIR="$ROOT/infra/certs"; mkdir -p "$DIR"; chmod 700 "$DIR"
LAN_IP="${1:-${SERVER_HOST:-$(hostname -I | awk '{print $1}')}}"
if [[ "$LAN_IP" =~ ^[0-9.]+$ ]]; then SAN_HOST="IP:$LAN_IP"; else SAN_HOST="DNS:$LAN_IP"; fi
if [[ -s "$DIR/server.crt" && "${FORCE:-0}" != 1 ]]; then echo "[gen_certs] exists: $DIR/server.crt"; exit 0; fi
openssl req -x509 -newkey rsa:2048 -nodes -days 365 \
  -keyout "$DIR/server.key" -out "$DIR/server.crt" \
  -subj "/CN=agrivision-mediamtx" \
  -addext "subjectAltName=IP:127.0.0.1,DNS:localhost,${SAN_HOST}" \
  -addext "basicConstraints=critical,CA:TRUE" 2>/dev/null
chmod 600 "$DIR/server.key"
echo "[gen_certs] wrote $DIR/server.crt (SAN 127.0.0.1, localhost, $LAN_IP)"
