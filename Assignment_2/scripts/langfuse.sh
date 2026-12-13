#!/usr/bin/env bash
# Local Langfuse for A2: scripts/langfuse.sh up | down | status | logs
# First "up" creates random secrets in infra/langfuse/.env and puts the API keys in Assignment_2/.env (both git-ignored).
# "down" keeps all traces (Docker volumes).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; D="$ROOT/infra/langfuse"; E="$D/.env"; URL=http://127.0.0.1:3003
dc() { docker compose --project-directory "$D" -f "$D/docker-compose.yml" --env-file "$E" "$@"; }
hex() { openssl rand -hex "$1"; }
init() {
  umask 077
  if [ ! -f "$E" ]; then
    { echo "# Local Langfuse secrets (generated, never commit). UI login = LANGFUSE_INIT_USER_EMAIL / LANGFUSE_INIT_USER_PASSWORD"
      echo "LANGFUSE_INIT_USER_EMAIL=admin@agrivision.test"
      echo "LANGFUSE_INIT_USER_PASSWORD=Av1-$(hex 9)"
      echo "LANGFUSE_INIT_PROJECT_PUBLIC_KEY=pk-lf-$(cat /proc/sys/kernel/random/uuid)"
      echo "LANGFUSE_INIT_PROJECT_SECRET_KEY=sk-lf-$(cat /proc/sys/kernel/random/uuid)"
      for k in POSTGRES_PASSWORD CLICKHOUSE_PASSWORD MINIO_ROOT_PASSWORD REDIS_AUTH SALT NEXTAUTH_SECRET; do echo "$k=$(hex 16)"; done
      echo "ENCRYPTION_KEY=$(hex 32)"; } > "$E"
    echo "created $E"
  fi
  touch "$ROOT/.env"
  if ! grep -qE '^LANGFUSE_PUBLIC_KEY=.+' "$ROOT/.env"; then
    sed -i -E '/^LANGFUSE_(PUBLIC_KEY|SECRET_KEY|HOST)=/d' "$ROOT/.env"
    [ -z "$(tail -c1 "$ROOT/.env")" ] || echo >> "$ROOT/.env"
    { echo "LANGFUSE_PUBLIC_KEY=$(sed -n 's/^LANGFUSE_INIT_PROJECT_PUBLIC_KEY=//p' "$E")"
      echo "LANGFUSE_SECRET_KEY=$(sed -n 's/^LANGFUSE_INIT_PROJECT_SECRET_KEY=//p' "$E")"
      echo "LANGFUSE_HOST=$URL"; } >> "$ROOT/.env"
    echo "added LANGFUSE_* to Assignment_2/.env"
  fi
}
case "${1:-}" in
  up) init; dc up -d
      for _ in $(seq 1 90); do curl -sf -m 3 "$URL/api/public/health" >/dev/null && { echo "Langfuse ready: $URL (login in infra/langfuse/.env)"; exit 0; }; sleep 2; done
      echo "Langfuse did not become ready; see: scripts/langfuse.sh logs"; exit 1 ;;
  down) [ -f "$E" ] && dc stop ;;
  status) dc ps; curl -s -m 3 "$URL/api/public/health"; echo ;;
  logs) dc logs --tail 60 ;;
  *) sed -n 2,4p "$0"; exit 2 ;;
esac
