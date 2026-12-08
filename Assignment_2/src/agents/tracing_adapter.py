"""Thin adapter over src/observability/tracing.py (owned by agent E). No-op if absent or failing."""
from __future__ import annotations
import contextlib, uuid


class _Noop:
    trace_id = None
    def end(self, *a, **k): pass
    def update(self, *a, **k): pass


class _NoopTrace(_Noop):
    def __init__(self): self.trace_id = None
    @contextlib.contextmanager
    def span(self, name, input=None, **k): yield _Noop()
    @contextlib.contextmanager
    def generation(self, name, model=None, input=None, **k): yield _Noop()


def start_trace(name, session_id=None, tags=None, input=None, metadata=None):
    try:
        from src.observability.tracing import get_tracer  # type: ignore
        h = get_tracer().start_trace(name=name, session_id=session_id, tags=tags, input=input, metadata=metadata)
        return h if h is not None else _NoopTrace()
    except Exception:
        return _NoopTrace()


@contextlib.contextmanager
def safe_span(handle, name, input=None, as_type="tool"):
    try:
        try:
            cm = handle.span(name, input=input, as_type=as_type)
        except TypeError:
            cm = handle.span(name, input=input)
        obj = cm.__enter__()
    except Exception:
        yield _Noop(); return
    try:
        yield obj
    finally:
        try: cm.__exit__(None, None, None)
        except Exception: pass
