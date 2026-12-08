#!/usr/bin/env bash
set -euo pipefail

assignment_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
repo_dir="$(cd "$assignment_dir/.." && pwd)"
archive_dir="$assignment_dir/media_archives"

cd "$archive_dir"
sha256sum -c SHA256SUMS
cat media_bundle.zip.part-* > media_bundle.zip

cd "$repo_dir"
python3 - <<'PY'
from pathlib import Path
from zipfile import ZipFile

archive = Path("Assignment_1/media_archives/media_bundle.zip")
with ZipFile(archive, "r") as zf:
    bad_member = zf.testzip()
    if bad_member:
        raise RuntimeError(f"Corrupt ZIP member: {bad_member}")
    zf.extractall(".")
PY

rm -f "$archive_dir/media_bundle.zip"
printf 'Restored Assignment_1/media/*.mp4\n'
