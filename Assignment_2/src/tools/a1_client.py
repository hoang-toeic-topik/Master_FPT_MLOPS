"""Read-only A1 clients: live HTTP (httpx, GET only) and ReplayA1Client (SYNTHETIC fixtures, time-shifted)."""
from __future__ import annotations
import json, os, re
from datetime import datetime, timedelta, timezone
from pathlib import Path
import httpx

PESTS = {"rice bug", "rice-leaf roller"}
DISEASES = {"blight", "rice blast"}
REPO = Path(__file__).resolve().parents[2]


class A1Error(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code, self.message = code, message


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def parse_time(v: str | None, now: datetime) -> datetime | None:
    if v in (None, ""):
        return None
    m = re.fullmatch(r"-(\d+)([smhd])", v.strip())
    if m:
        n, u = int(m.group(1)), m.group(2)
        return now - timedelta(**{{"s": "seconds", "m": "minutes", "h": "hours", "d": "days"}[u]: n})
    try:
        t = datetime.fromisoformat(v.strip().replace("Z", "+00:00"))
    except ValueError as e:
        raise A1Error("INVALID_ARGUMENT", f"bad time value {v!r}") from e
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def iso(t: datetime) -> str:
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def aggregate_events(events: list[dict], since: datetime | None, until: datetime | None,
                     incident_gap_seconds: float = 10, bucket_seconds: int = 60) -> dict:
    """Client-side aggregation implementing contracts/README.md definitions."""
    by_stream: dict = {}
    buckets: dict = {}
    last_seen: dict = {}
    for ev in sorted(events, key=lambda e: (e["stream_id"], e["captured_at"])):
        s = by_stream.setdefault(ev["stream_id"], {"frames_inferred": 0, "frames_with_detections": 0, "boxes_total": 0, "by_class": {}})
        s["frames_inferred"] += 1
        t = datetime.fromisoformat(ev["captured_at"].replace("Z", "+00:00"))
        if ev["detections"]:
            s["frames_with_detections"] += 1
        s["boxes_total"] += len(ev["detections"])
        seen_cls: dict = {}
        for d in ev["detections"]:
            seen_cls.setdefault(d["class_name"], []).append(d["confidence"])
        for cls, confs in seen_cls.items():
            c = s["by_class"].setdefault(cls, {"boxes": 0, "frames": 0, "incidents": 0, "_sum": 0.0, "max_conf": 0.0, "low_conf_boxes": 0})
            c["boxes"] += len(confs); c["frames"] += 1; c["_sum"] += sum(confs)
            c["max_conf"] = max(c["max_conf"], max(confs))
            c["low_conf_boxes"] += sum(1 for x in confs if x < 0.4)
            key = (ev["stream_id"], cls)
            if key not in last_seen or (t - last_seen[key]).total_seconds() > incident_gap_seconds:
                c["incidents"] += 1
            last_seen[key] = t
            c["last_seen_at"] = iso(t)
            bt = iso(datetime.fromtimestamp(int(t.timestamp()) // bucket_seconds * bucket_seconds, timezone.utc))
            buckets[(bt, ev["stream_id"], cls)] = buckets.get((bt, ev["stream_id"], cls), 0) + len(confs)
    for s in by_stream.values():
        for c in s["by_class"].values():
            c["mean_conf"] = round(c.pop("_sum") / c["boxes"], 3)
            c["max_conf"] = round(c["max_conf"], 3)
    return {"window": {"since": iso(since) if since else None, "until": iso(until) if until else None},
            "by_stream": by_stream,
            "buckets": [{"t": k[0], "stream_id": k[1], "class_name": k[2], "boxes": v} for k, v in sorted(buckets.items())],
            "definitions": {"boxes": "one box in one inferred frame (repeated sightings counted again)",
                            "frames": "inferred frames containing >=1 box of the class",
                            "incidents": f"consecutive frames of same (stream,class) with gaps <= {incident_gap_seconds}s; NOT unique pest counts"}}


class HttpA1Client:
    mode = "live"

    def __init__(self, base_url: str | None = None, timeout: float = 5.0, transport=None):
        self.base_url = (base_url or os.getenv("A1_BASE_URL", "http://127.0.0.1:8001")).rstrip("/")
        self._c = httpx.Client(base_url=self.base_url, timeout=timeout, transport=transport)

    def now(self) -> datetime:
        return utcnow()

    def _get(self, path: str, params: dict | None = None) -> dict:
        params = {k: v for k, v in (params or {}).items() if v not in (None, "")}
        try:
            r = self._c.get(path, params=params)
        except (httpx.ConnectError, httpx.TimeoutException, httpx.NetworkError) as e:
            raise A1Error("UNAVAILABLE", f"A1 API unreachable at {self.base_url}: {type(e).__name__}") from e
        if r.status_code >= 400:
            try:
                err = r.json()["error"]; code, msg = err.get("code", "INTERNAL"), err.get("message", "")
            except Exception:
                code, msg = ("NOT_FOUND" if r.status_code == 404 else "INVALID_ARGUMENT" if r.status_code < 500 else "UNAVAILABLE"), r.text[:200]
            raise A1Error(code, msg)
        return r.json()

    def health(self) -> dict:
        return self._get("/health")

    def list_streams(self) -> list[dict]:
        return self._get("/api/v1/streams")["items"]

    def get_detections(self, *, stream_id=None, class_name=None, since=None, until=None, min_confidence=None,
                       limit=100, only_with_detections=False) -> dict:
        return self._get("/api/v1/detections", {"stream_id": stream_id, "class_name": class_name, "since": since, "until": until,
                                                "min_confidence": min_confidence, "limit": min(int(limit), 1000),
                                                "only_with_detections": str(bool(only_with_detections)).lower()})

    def aggregate(self, *, since=None, until=None, stream_id=None, bucket_seconds=60, incident_gap_seconds=10) -> dict:
        return self._get("/api/v1/detections/aggregate", {"since": since, "until": until, "stream_id": stream_id,
                                                          "bucket_seconds": bucket_seconds, "incident_gap_seconds": incident_gap_seconds})


class ReplayA1Client:
    """Same interface as HttpA1Client, backed by SYNTHETIC fixtures. Shifts fixture anchor_time to now."""
    mode = "replay"

    def __init__(self, fixtures_dir: str | Path | None = None, now: datetime | str | None = None):
        d = Path(fixtures_dir or os.getenv("A2_REPLAY_FIXTURES", REPO / "fixtures" / "events"))
        self.manifest = json.loads((d / "manifest.json").read_text())
        now = now or os.getenv("A2_REPLAY_NOW")
        self._now = parse_time(now, utcnow()) if isinstance(now, str) else (now or utcnow())
        anchor = parse_time(self.manifest["anchor_time"], self._now)
        shift = self._now - anchor
        self.events: list[dict] = []
        for f in sorted(d.glob("CAM*.jsonl")):
            for line in f.read_text().splitlines():
                if not line.strip():
                    continue
                ev = json.loads(line)
                for k in ("captured_at", "inferred_at"):
                    ev[k] = iso(parse_time(ev[k], self._now) + shift)
                self.events.append(ev)
        self.events.sort(key=lambda e: e["captured_at"], reverse=True)

    def now(self) -> datetime:
        return self._now

    def health(self) -> dict:
        return {"status": "ok", "mode": "replay", "model_id": "synthetic-replay-fixture", "model_loaded": False,
                "time": iso(self._now), "synthetic": True}

    def list_streams(self) -> list[dict]:
        out = []
        for s in self.manifest["streams"]:
            evs = [e for e in self.events if e["stream_id"] == s["stream_id"]]
            last = evs[0]["captured_at"] if evs else None
            out.append({**s, "last_capture_at": last, "last_inference_at": evs[0]["inferred_at"] if evs else None,
                        "frames_received": len(evs), "frames_inferred": len(evs), "frames_dropped": 0, "inferred_fps": None})
        return out

    def _check_stream(self, stream_id):
        if stream_id and stream_id not in {s["stream_id"] for s in self.manifest["streams"]}:
            raise A1Error("NOT_FOUND", f"unknown stream_id {stream_id}")

    def _filter(self, stream_id, since, until, class_name=None, min_confidence=None):
        self._check_stream(stream_id)
        s, u = parse_time(since, self._now), parse_time(until, self._now)
        res = []
        for e in self.events:
            t = parse_time(e["captured_at"], self._now)
            if (stream_id and e["stream_id"] != stream_id) or (s and t < s) or (u and t > u):
                continue
            if class_name or min_confidence is not None:
                dets = [d for d in e["detections"] if (not class_name or d["class_name"] == class_name)
                        and (min_confidence is None or d["confidence"] >= float(min_confidence))]
                e = {**e, "detections": dets}
            res.append(e)
        return res, s, u

    def get_detections(self, *, stream_id=None, class_name=None, since=None, until=None, min_confidence=None,
                       limit=100, only_with_detections=False) -> dict:
        evs, _, _ = self._filter(stream_id, since, until, class_name, min_confidence)
        if only_with_detections or class_name or min_confidence is not None:
            evs = [e for e in evs if e["detections"]]
        items = evs[: min(int(limit), 1000)]
        return {"items": items, "next_cursor": None, "count": len(items), "total_matching": len(evs)}

    def aggregate(self, *, since=None, until=None, stream_id=None, bucket_seconds=60, incident_gap_seconds=10) -> dict:
        evs, s, u = self._filter(stream_id, since, until)
        return aggregate_events(evs, s, u, incident_gap_seconds, bucket_seconds)


def make_client(mode: str = "replay"):
    return HttpA1Client() if mode == "live" else ReplayA1Client()
