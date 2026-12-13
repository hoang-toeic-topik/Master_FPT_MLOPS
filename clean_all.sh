#!/usr/bin/env bash
# Free disk space: delete only what ./start_all.sh can create or download again.
#   ./clean_all.sh            environments, unpacked videos, TensorRT engine, MediaMTX, Langfuse containers and images
#   KEEP_VENV=1 ./clean_all.sh   keep the Python environments (the next start is much faster)
# Never touched: .env files, the detection history (Assignment_1/data), Langfuse traces (Docker volumes), reports, anything in git.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"; cd "$ROOT"
free() { df --output=avail -BM . | tail -1 | tr -dc 0-9; }
B=$(free)
./stop_all.sh || true
if [ -z "${KEEP_VENV:-}" ]; then rm -rf Assignment_1/.venv Assignment_2/.venv slides/.venv; fi
# videos: only if the archive in git is intact, because they are restored from it
if (cd Assignment_1/media_archives && sha256sum --status -c SHA256SUMS); then
  rm -rf Assignment_1/media/stream_cache
  rm -f Assignment_1/media/{av1_rice_bug,av2_leaf_roller,av3_rice_disease}.mp4 Assignment_1/media/{heldout,synthetic}_av[1-5].mp4
else
  echo "Videos kept: the archive in Assignment_1/media_archives is incomplete"
fi
rm -rf Assignment_1/infra/bin Assignment_1/models/*/trt_cache
find . -path ./.git -prune -o -type d \( -name __pycache__ -o -name .pytest_cache \) -prune -exec rm -rf {} +
D=Assignment_2/infra/langfuse
if [ -f "$D/.env" ] && command -v docker >/dev/null; then
  C=(docker compose --project-directory "$D" -f "$D/docker-compose.yml" --env-file "$D/.env")
  IMAGES=$("${C[@]}" config --images | sort -u)
  "${C[@]}" down >/dev/null 2>&1 || true          # no -v: the volumes with the traces stay
  for i in $IMAGES; do docker image rm "$i" >/dev/null 2>&1 || echo "Docker image kept (used by something else): $i"; done
fi
echo "Freed about $(( $(free) - B )) MB. Start again with ./start_all.sh"
