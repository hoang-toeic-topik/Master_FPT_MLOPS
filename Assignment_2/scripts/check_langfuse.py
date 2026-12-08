#!/usr/bin/env python
"""Verify Langfuse credentials/connectivity via SDK auth_check() without printing secrets.

Usage: uv run python scripts/check_langfuse.py [--send-test-trace]
Exit 0 = authenticated, 2 = not configured, 1 = configured but failed.
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from observability.tracing import Tracer, TracingConfig  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--send-test-trace", action="store_true")
a = ap.parse_args()
cfg = TracingConfig.from_env()
import langfuse
print(json.dumps({"langfuse_sdk": langfuse.__version__, **cfg.describe()}, indent=2))
if not cfg.langfuse_enabled:
    print("NOT CONFIGURED: set LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY / LANGFUSE_HOST in .env"); sys.exit(2)
t = Tracer(cfg)
if t._client is None:
    print(f"INIT FAILED: {t.init_error}"); sys.exit(1)
try:
    ok = t._client.auth_check()
except Exception as e:
    print(f"AUTH FAILED: {type(e).__name__}"); sys.exit(1)
print(f"auth_check: {ok}")
if ok and a.send_test_trace:
    with t.start_trace("agrivision.check_langfuse", tags=["check", "mode:test"], input={"ping": True}) as h:
        with h.span("noop", as_type="tool") as s:
            s.end(output={"pong": True})
        h.score("connectivity", 1.0, comment="check_langfuse.py test score")
        h.end(output={"ok": True})
    t.flush()
    print(f"test trace_id={h.trace_id} url={h.url}")
sys.exit(0 if ok else 1)
