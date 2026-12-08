#!/usr/bin/env bash
# Download the official MediaMTX Linux amd64 release binary into infra/bin/ (idempotent).
# Verifies SHA256 against the release's published checksums.sha256.
# Usage: scripts/setup_mediamtx.sh            (version pinned below)
#        MEDIAMTX_VERSION=v1.22.1 scripts/setup_mediamtx.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VERSION="${MEDIAMTX_VERSION:-v1.22.1}"
ARCH="linux_amd64"
BIN_DIR="$ROOT/infra/bin"
TARBALL="mediamtx_${VERSION}_${ARCH}.tar.gz"
BASE="https://github.com/bluenviron/mediamtx/releases/download/${VERSION}"

mkdir -p "$BIN_DIR"
if [[ -x "$BIN_DIR/mediamtx" ]] && [[ "$("$BIN_DIR/mediamtx" --version 2>/dev/null || true)" == "$VERSION" ]]; then
  echo "[setup_mediamtx] mediamtx $VERSION already installed at $BIN_DIR/mediamtx"
  exit 0
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
echo "[setup_mediamtx] downloading $BASE/$TARBALL"
curl -fsSL -o "$TMP/$TARBALL" "$BASE/$TARBALL"
curl -fsSL -o "$TMP/checksums.sha256" "$BASE/checksums.sha256"
# checksums.sha256 lines look like: "<sha256> *<file>" (binary mode marker) or "<sha256>  <file>"
EXPECTED="$(awk -v f="$TARBALL" '{n=$2; sub(/^\*/,"",n); if (n==f) print $1}' "$TMP/checksums.sha256")"
if [[ -z "$EXPECTED" ]]; then
  echo "[setup_mediamtx] ERROR: $TARBALL not listed in checksums.sha256" >&2; exit 1
fi
ACTUAL="$(sha256sum "$TMP/$TARBALL" | awk '{print $1}')"
if [[ "$EXPECTED" != "$ACTUAL" ]]; then
  echo "[setup_mediamtx] ERROR: checksum mismatch (expected $EXPECTED, got $ACTUAL)" >&2; exit 1
fi
echo "[setup_mediamtx] sha256 OK: $ACTUAL"
# Extract only the binary; we ship our own infra/mediamtx.yml.
tar -xzf "$TMP/$TARBALL" -C "$TMP" mediamtx LICENSE 2>/dev/null || tar -xzf "$TMP/$TARBALL" -C "$TMP" mediamtx
install -m 0755 "$TMP/mediamtx" "$BIN_DIR/mediamtx"
[[ -f "$TMP/LICENSE" ]] && cp "$TMP/LICENSE" "$BIN_DIR/MEDIAMTX_LICENSE"
echo "[setup_mediamtx] installed: $("$BIN_DIR/mediamtx" --version)"
