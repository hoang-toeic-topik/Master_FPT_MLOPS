#!/usr/bin/env python
"""Dump recorded DetectionEvents from the A1 SQLite store as JSONL (Assignment 2 replay fixtures).

Every exported event is validated against contracts/detection_event.schema.json. The original
source_mode is preserved (mock events stay "mock"); pass --as-replay to relabel them "replay"
(the contract's mode for recorded fixtures) and keep the original under a sidecar manifest.

  uv run python scripts/export_events_fixture.py --since=-2h --out reports/pipeline/events_fixture.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.api.main import parse_time  # noqa: E402
from src.common.events import validate_event_dict  # noqa: E402
from src.common.settings import Settings  # noqa: E402
from src.pipeline.store import EventStore  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(Settings.from_env().db_path))
    ap.add_argument("--out", required=True)
    ap.add_argument("--since"), ap.add_argument("--until")
    ap.add_argument("--stream-id"), ap.add_argument("--class-name")
    ap.add_argument("--only-with-detections", action="store_true")
    ap.add_argument("--max-events", type=int, default=100_000)
    ap.add_argument("--as-replay", action="store_true", help="relabel source_mode as 'replay'")
    a = ap.parse_args()

    if not Path(a.db).exists():
        print(f"no event DB at {a.db}", file=sys.stderr)
        return 1
    store = EventStore(a.db)
    cur, events = None, []
    while len(events) < a.max_events:
        items, cur = store.query(stream_id=a.stream_id, class_name=a.class_name,
                                 since_us=parse_time(a.since, "since"), until_us=parse_time(a.until, "until"),
                                 only_with_detections=a.only_with_detections,
                                 limit=min(1000, a.max_events - len(events)), cursor=cur)
        events += items
        if not cur:
            break
    events.reverse()  # chronological order for replay
    modes: dict[str, int] = {}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for e in events:
            modes[e["source_mode"]] = modes.get(e["source_mode"], 0) + 1
            if a.as_replay:
                e["source_mode"] = "replay"
            validate_event_dict(e)
            f.write(json.dumps(e, separators=(",", ":")) + "\n")
    manifest = {"exported_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"), "db": a.db,
                "count": len(events), "original_source_modes": modes, "relabelled_as_replay": a.as_replay,
                "filters": {k: getattr(a, k) for k in ("since", "until", "stream_id", "class_name",
                                                       "only_with_detections")},
                "schema": "contracts/detection_event.schema.json v1.0.0",
                "warning": "mock/synthetic events are NOT real detections"}
    out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({"out": str(out), "count": len(events), "original_source_modes": modes}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
