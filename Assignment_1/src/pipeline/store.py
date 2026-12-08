"""SQLite (WAL) detection event store with async batched writer, retention, queries, aggregate."""
from __future__ import annotations

import base64
import json
import queue
import sqlite3
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
  rowid INTEGER PRIMARY KEY AUTOINCREMENT,
  event_id TEXT UNIQUE NOT NULL,
  stream_id TEXT NOT NULL,
  frame_id INTEGER NOT NULL,
  captured_us INTEGER NOT NULL,
  source_mode TEXT NOT NULL,
  n_det INTEGER NOT NULL,
  json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_events_stream_time ON events(stream_id, captured_us);
CREATE INDEX IF NOT EXISTS ix_events_time ON events(captured_us);
CREATE TABLE IF NOT EXISTS dets (
  event_rowid INTEGER NOT NULL,
  stream_id TEXT NOT NULL,
  captured_us INTEGER NOT NULL,
  class_name TEXT NOT NULL,
  confidence REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_dets_class_time ON dets(class_name, captured_us);
CREATE INDEX IF NOT EXISTS ix_dets_event ON dets(event_rowid);
CREATE INDEX IF NOT EXISTS ix_dets_stream_time ON dets(stream_id, captured_us);
"""


def parse_iso_us(s: str) -> int:
    dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1_000_000)


def us_to_iso(us: int) -> str:
    return datetime.fromtimestamp(us / 1e6, timezone.utc).isoformat().replace("+00:00", "Z")


def encode_cursor(captured_us: int, rowid: int) -> str:
    return base64.urlsafe_b64encode(f"{captured_us}:{rowid}".encode()).decode()


def decode_cursor(c: str) -> tuple[int, int]:
    a, b = base64.urlsafe_b64decode(c.encode()).decode().split(":")
    return int(a), int(b)


class EventStore:
    def __init__(self, path: str | Path, retention_days: float = 7.0, retention_max_events: int = 2_000_000,
                 writer_queue_max: int = 5000):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.retention_days = retention_days
        self.retention_max_events = retention_max_events
        self._q: queue.Queue = queue.Queue(maxsize=writer_queue_max)
        self.write_dropped = 0
        self.written = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._local = threading.local()
        c = self._conn()
        c.executescript(SCHEMA)
        c.commit()

    def _conn(self) -> sqlite3.Connection:
        c = getattr(self._local, "c", None)
        if c is None:
            c = sqlite3.connect(self.path, timeout=10, check_same_thread=False)
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("PRAGMA synchronous=NORMAL")
            self._local.c = c
        return c

    # ---------------- writing ----------------
    def insert_many(self, events: list[dict]) -> None:
        c = self._conn()
        with c:
            for ev in events:
                cu = parse_iso_us(ev["captured_at"])
                cur = c.execute(
                    "INSERT OR IGNORE INTO events(event_id,stream_id,frame_id,captured_us,source_mode,n_det,json)"
                    " VALUES (?,?,?,?,?,?,?)",
                    (ev["event_id"], ev["stream_id"], ev["frame_id"], cu, ev["source_mode"],
                     len(ev["detections"]), json.dumps(ev, separators=(",", ":"))))
                if cur.rowcount:
                    rid = cur.lastrowid
                    c.executemany("INSERT INTO dets VALUES (?,?,?,?,?)",
                                  [(rid, ev["stream_id"], cu, d["class_name"], d["confidence"])
                                   for d in ev["detections"]])
        self.written += len(events)

    def submit(self, ev: dict) -> bool:
        try:
            self._q.put_nowait(ev)
            return True
        except queue.Full:
            self.write_dropped += 1
            return False

    def queue_depth(self) -> int:
        return self._q.qsize()

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="event-writer", daemon=True)
        self._thread.start()

    def _drain(self, max_n=500) -> list[dict]:
        out = []
        try:
            while len(out) < max_n:
                out.append(self._q.get_nowait())
        except queue.Empty:
            pass
        return out

    def _run(self) -> None:
        last_ret = 0.0
        while not self._stop.is_set():
            self._stop.wait(0.3)
            batch = self._drain()
            if batch:
                self.insert_many(batch)
            if time.time() - last_ret > 60:
                self.apply_retention()
                last_ret = time.time()
        while True:
            batch = self._drain()
            if not batch:
                break
            self.insert_many(batch)

    def stop(self, timeout: float = 3.0) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout)

    def apply_retention(self) -> int:
        c = self._conn()
        cutoff = int((time.time() - self.retention_days * 86400) * 1e6)
        with c:
            r = c.execute("SELECT rowid FROM events ORDER BY rowid DESC LIMIT 1 OFFSET ?",
                          (self.retention_max_events,)).fetchone()
            min_rowid = r[0] if r else -1
            n = c.execute("DELETE FROM events WHERE captured_us < ? OR rowid <= ?", (cutoff, min_rowid)).rowcount
            if n:
                c.execute("DELETE FROM dets WHERE event_rowid NOT IN (SELECT rowid FROM events)")
        return n

    # ---------------- reading ----------------
    def query(self, *, stream_id=None, class_name=None, since_us=None, until_us=None, min_confidence=None,
              limit=100, cursor=None, only_with_detections=False) -> tuple[list[dict], str | None]:
        where, args = [], []
        if stream_id:
            where.append("e.stream_id = ?"); args.append(stream_id)
        if since_us is not None:
            where.append("e.captured_us >= ?"); args.append(since_us)
        if until_us is not None:
            where.append("e.captured_us <= ?"); args.append(until_us)
        if only_with_detections:
            where.append("e.n_det > 0")
        if class_name or min_confidence is not None:
            sub, sargs = ["d.event_rowid = e.rowid"], []
            if class_name:
                sub.append("d.class_name = ?"); sargs.append(class_name)
            if min_confidence is not None:
                sub.append("d.confidence >= ?"); sargs.append(min_confidence)
            where.append(f"EXISTS (SELECT 1 FROM dets d WHERE {' AND '.join(sub)})"); args += sargs
        if cursor:
            cu, rid = decode_cursor(cursor)
            where.append("(e.captured_us < ? OR (e.captured_us = ? AND e.rowid < ?))"); args += [cu, cu, rid]
        sql = "SELECT e.rowid, e.captured_us, e.json FROM events e"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY e.captured_us DESC, e.rowid DESC LIMIT ?"
        rows = self._conn().execute(sql, args + [limit + 1]).fetchall()
        more = len(rows) > limit
        rows = rows[:limit]
        items = []
        for _, _, js in rows:
            ev = json.loads(js)
            if class_name or min_confidence is not None:
                ev["detections"] = [d for d in ev["detections"]
                                    if (not class_name or d["class_name"] == class_name)
                                    and (min_confidence is None or d["confidence"] >= min_confidence)]
            items.append(ev)
        nxt = encode_cursor(rows[-1][1], rows[-1][0]) if more and rows else None
        return items, nxt

    def stream_ids(self) -> list[str]:
        return [r[0] for r in self._conn().execute("SELECT DISTINCT stream_id FROM events ORDER BY stream_id")]

    def aggregate(self, *, since_us: int, until_us: int, stream_id=None, bucket_seconds=60,
                  incident_gap_seconds=10.0) -> dict:
        c = self._conn()
        w, a = "captured_us >= ? AND captured_us <= ?", [since_us, until_us]
        if stream_id:
            w += " AND stream_id = ?"; a.append(stream_id)
        by_stream: dict = {}
        for sid, n, nwd, boxes in c.execute(
                f"SELECT stream_id, COUNT(*), SUM(n_det>0), SUM(n_det) FROM events WHERE {w} GROUP BY stream_id", a):
            by_stream[sid] = {"frames_inferred": n, "frames_with_detections": nwd or 0,
                              "boxes_total": boxes or 0, "by_class": {}}
        # per (stream, class): boxes, frames, conf stats
        for sid, cls, boxes, frames, mean_c, max_c in c.execute(
                f"SELECT stream_id, class_name, COUNT(*), COUNT(DISTINCT event_rowid), AVG(confidence), MAX(confidence)"
                f" FROM dets WHERE {w} GROUP BY stream_id, class_name", a):
            by_stream.setdefault(sid, {"frames_inferred": 0, "frames_with_detections": 0, "boxes_total": 0,
                                       "by_class": {}})
            by_stream[sid]["by_class"][cls] = {"boxes": boxes, "frames": frames, "incidents": 0,
                                               "mean_conf": round(mean_c, 4), "max_conf": round(max_c, 4)}
        # incidents: temporal dedup of frames per (stream, class) with gap <= incident_gap_seconds
        last: dict = {}
        gap_us = incident_gap_seconds * 1e6
        for sid, cls, cu in c.execute(
                f"SELECT DISTINCT stream_id, class_name, captured_us FROM dets WHERE {w}"
                f" ORDER BY stream_id, class_name, captured_us", a):
            k = (sid, cls)
            if k not in last or cu - last[k] > gap_us:
                by_stream[sid]["by_class"][cls]["incidents"] += 1
            last[k] = cu
        bucket_us = int(bucket_seconds * 1e6)
        buckets = defaultdict(int)
        for sid, cls, b, n in c.execute(
                f"SELECT stream_id, class_name, (captured_us / ?) AS b, COUNT(*) FROM dets WHERE {w}"
                f" GROUP BY stream_id, class_name, b ORDER BY b", [bucket_us] + a):
            buckets[(b, sid, cls)] += n
        return {
            "window": {"since": us_to_iso(since_us), "until": us_to_iso(until_us)},
            "by_stream": by_stream,
            "buckets": [{"t": us_to_iso(b * bucket_us), "stream_id": s, "class_name": cl, "boxes": n}
                        for (b, s, cl), n in sorted(buckets.items())],
            "definitions": {
                "boxes": "frame detections: one box in one inferred frame (same pest in 50 frames = 50 boxes)",
                "frames": "inferred frames containing >=1 box of the class",
                "incidents": f"runs of frames of the same (stream_id, class_name) whose consecutive gaps are "
                             f"<= {incident_gap_seconds}s merged into one; NOT a verified unique pest count",
                "bucket_seconds": bucket_seconds, "incident_gap_seconds": incident_gap_seconds,
                "note": "absence of boxes is not evidence that plants are healthy",
            },
        }
