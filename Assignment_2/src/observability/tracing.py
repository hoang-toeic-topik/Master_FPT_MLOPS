"""AgriVision A2 tracing facade over the Langfuse Python SDK (verified against langfuse==5.3.0).

Design goals
------------
* One small, stable interface for the agent code (owned by Agent A) so that the
  agent never imports ``langfuse`` directly.
* **Never crash the agent**: every telemetry call is wrapped; failures are logged
  once at WARNING level and the agent continues.
* **Works without credentials**: when ``LANGFUSE_PUBLIC_KEY``/``LANGFUSE_SECRET_KEY``
  are absent, Langfuse is not initialised at all (no network). Every trace, span,
  generation and score is still written to a local JSONL log
  (``reports/runtime/traces.jsonl`` by default) so runs remain inspectable.
* **Sends real traces automatically** when credentials exist (Langfuse Cloud or
  self-hosted, ``LANGFUSE_HOST`` / ``LANGFUSE_BASE_URL``).
* **Redaction**: inputs/outputs/metadata pass through :func:`redact` (secret-like
  keys and token-looking strings are masked, long strings truncated) before
  leaving the process or being written locally.

Langfuse SDK calls used (all verified in the installed package source):
  ``Langfuse(public_key=, secret_key=, base_url=)``,
  ``Langfuse.start_as_current_observation(as_type="agent"|"span"|"tool"|"generation", ...)``,
  ``LangfuseObservationWrapper.start_as_current_observation`` (explicit parent),
  ``langfuse.propagate_attributes(session_id=, user_id=, tags=, metadata=, trace_name=)``,
  ``LangfuseObservationWrapper.update(output=, metadata=, usage_details=, level=, status_message=)``,
  ``Langfuse.create_score(name=, value=, trace_id=, observation_id=, data_type=, comment=)``,
  ``Langfuse.get_trace_url(trace_id=)``, ``Langfuse.flush()``,
  ``langfuse.langchain.CallbackHandler(trace_context={"trace_id", "parent_span_id"})``.

Usage (agent side)::

    from observability.tracing import get_tracer

    tracer = get_tracer()
    with tracer.start_trace("agrivision.ask", session_id=sid,
                            tags=["mode:replay", "llm:deterministic"],
                            input={"question": q}) as trace:
        with trace.span("monitoring_agent", input={...}) as sp:
            with trace.span("tool:aggregate_detections", input=args, as_type="tool") as tool:
                tool.end(output=summary)
        with trace.generation("planner", model="gpt-x", input=msgs) as gen:
            gen.end(output=text, usage={"input": 10, "output": 20})
        trace.score("task_success", 1.0, comment="...")
        trace.end(output={"answer": answer})
    tracer.flush()

``start_trace`` may also be used without ``with`` — then call ``trace.end()``
explicitly (it is idempotent).
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

logger = logging.getLogger("agrivision.observability")

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOCAL_LOG = REPO_ROOT / "reports" / "runtime" / "traces.jsonl"

# --------------------------------------------------------------------------- #
# Redaction
# --------------------------------------------------------------------------- #
_SECRET_KEY_RE = re.compile(
    r"(api[_-]?key|secret|token|password|passwd|authorization|cookie|credential|private[_-]?key)",
    re.IGNORECASE,
)
_SECRET_VALUE_RES = [
    re.compile(r"\b(sk|pk)-lf-[A-Za-z0-9-]{8,}"),  # Langfuse keys
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"),  # OpenAI/Anthropic-style keys
    re.compile(r"\b(gh[pousr]_[A-Za-z0-9]{20,})"),  # GitHub tokens
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}"),  # Google API keys
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._-]{12,}"),
    re.compile(r"(?i)(rtsp|https?)://[^/\s:@]+:[^/\s@]+@"),  # credentials in URLs
]
MAX_STR_LEN = 4000
MAX_LIST_LEN = 200
MAX_DEPTH = 8


def _redact_str(s: str) -> str:
    for rx in _SECRET_VALUE_RES:
        s = rx.sub("[REDACTED]", s)
    if len(s) > MAX_STR_LEN:
        s = s[:MAX_STR_LEN] + f"...[truncated {len(s) - MAX_STR_LEN} chars]"
    return s


def redact(value: Any, _depth: int = 0) -> Any:
    """Return a JSON-safe, redacted copy of ``value``.

    * dict keys that look secret (api_key, token, password, ...) -> "[REDACTED]"
    * token-looking substrings in strings -> "[REDACTED]"
    * long strings / lists truncated; objects converted via ``model_dump``/``dict``/``str``.
    """
    try:
        if _depth > MAX_DEPTH:
            return "[max-depth]"
        if value is None or isinstance(value, (bool, int, float)):
            return value
        if isinstance(value, str):
            return _redact_str(value)
        if isinstance(value, bytes):
            return f"[bytes len={len(value)}]"
        if isinstance(value, datetime):
            return value.isoformat()
        if isinstance(value, dict):
            out = {}
            for k, v in value.items():
                ks = str(k)
                out[ks] = "[REDACTED]" if _SECRET_KEY_RE.search(ks) else redact(v, _depth + 1)
            return out
        if isinstance(value, (list, tuple, set)):
            seq = list(value)
            items = [redact(v, _depth + 1) for v in seq[:MAX_LIST_LEN]]
            if len(seq) > MAX_LIST_LEN:
                items.append(f"[+{len(seq) - MAX_LIST_LEN} more]")
            return items
        if hasattr(value, "model_dump"):
            return redact(value.model_dump(mode="json"), _depth + 1)
        if hasattr(value, "__dataclass_fields__"):
            from dataclasses import asdict

            return redact(asdict(value), _depth + 1)
        return _redact_str(str(value))
    except Exception:  # pragma: no cover - redaction must never raise
        return "[unserializable]"


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
def _env(name: str) -> Optional[str]:
    v = os.environ.get(name)
    return v.strip() if v and v.strip() else None


@dataclass
class TracingConfig:
    public_key: Optional[str] = None
    secret_key: Optional[str] = None
    host: Optional[str] = None
    disabled: bool = False
    local_log_path: Optional[Path] = DEFAULT_LOCAL_LOG
    release: Optional[str] = None

    @property
    def langfuse_enabled(self) -> bool:
        return bool(self.public_key and self.secret_key) and not self.disabled

    @classmethod
    def from_env(cls, load_dotenv_file: bool = True) -> "TracingConfig":
        if load_dotenv_file:
            try:
                from dotenv import load_dotenv

                load_dotenv(REPO_ROOT / ".env", override=False)
            except Exception:
                pass
        local = os.environ.get("A2_TRACE_LOG", str(DEFAULT_LOCAL_LOG))
        return cls(
            public_key=_env("LANGFUSE_PUBLIC_KEY"),
            secret_key=_env("LANGFUSE_SECRET_KEY"),
            host=_env("LANGFUSE_HOST") or _env("LANGFUSE_BASE_URL"),
            disabled=(_env("A2_TRACING_DISABLED") or "").lower() in {"1", "true", "yes"},
            local_log_path=None if local.lower() in {"", "0", "off", "none", "false"} else Path(local),
            release=_env("A2_RELEASE"),
        )

    def describe(self) -> Dict[str, Any]:
        """Non-secret description (safe to print/log)."""
        return {
            "langfuse_enabled": self.langfuse_enabled,
            "host": self.host or ("https://cloud.langfuse.com (SDK default)" if self.langfuse_enabled else None),
            "public_key_set": bool(self.public_key),
            "secret_key_set": bool(self.secret_key),
            "disabled_flag": self.disabled,
            "local_log_path": str(self.local_log_path) if self.local_log_path else None,
        }


# --------------------------------------------------------------------------- #
# Local JSONL sink
# --------------------------------------------------------------------------- #
class LocalTraceLog:
    def __init__(self, path: Optional[Path]):
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        self._warned = False

    def write(self, record: Dict[str, Any]) -> None:
        if not self.path:
            return
        try:
            rec = {"ts": datetime.now(timezone.utc).isoformat(), **record}
            line = json.dumps(redact(rec), ensure_ascii=False, default=str)
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(line + "\n")
        except Exception as e:  # pragma: no cover
            if not self._warned:
                logger.warning("local trace log write failed: %s", e)
                self._warned = True


def _safe(fn_name: str):
    """Decorator: swallow + log telemetry exceptions."""

    def deco(fn):
        def wrapper(*a, **kw):
            try:
                return fn(*a, **kw)
            except Exception as e:
                logger.warning("telemetry %s failed (ignored): %s: %s", fn_name, type(e).__name__, e)
                return None

        wrapper.__name__ = fn.__name__
        wrapper.__doc__ = fn.__doc__
        return wrapper

    return deco


# --------------------------------------------------------------------------- #
# Observation (span / generation / tool) handle
# --------------------------------------------------------------------------- #
class ObservationHandle:
    """Returned by ``TraceHandle.span()`` / ``.generation()``. ``end`` is idempotent."""

    def __init__(self, trace: "TraceHandle", name: str, kind: str, lf_obs: Any = None,
                 parent_id: Optional[str] = None):
        self.trace = trace
        self.name = name
        self.kind = kind
        self._lf = lf_obs
        self.id = getattr(lf_obs, "id", None) or uuid.uuid4().hex[:16]
        self.parent_id = parent_id
        self._t0 = time.perf_counter()
        self.ended = False
        self.output: Any = None
        self.level: Optional[str] = None

    @property
    def latency_ms(self) -> float:
        return round((time.perf_counter() - self._t0) * 1000.0, 2)

    @_safe("observation.update")
    def update(self, **kw: Any) -> None:
        """Forward to Langfuse ``update`` (output, metadata, level, status_message, model, usage...)."""
        if "usage" in kw:
            kw["usage_details"] = _normalize_usage(kw.pop("usage"))
        for k in ("input", "output", "metadata"):
            if k in kw:
                kw[k] = redact(kw[k])
        if "level" in kw:
            self.level = kw["level"]
        self.trace._local({"event": "observation.update", "observation_id": self.id, "name": self.name, **kw})
        if self._lf is not None:
            self._lf.update(**kw)

    @_safe("observation.end")
    def end(self, output: Any = None, metadata: Optional[Dict[str, Any]] = None,
            usage: Optional[Dict[str, Any]] = None, error: Optional[str] = None) -> None:
        if self.ended:
            return
        self.ended = True
        self.output = output
        upd: Dict[str, Any] = {}
        if output is not None:
            upd["output"] = redact(output)
        md = dict(metadata or {})
        md["latency_ms"] = self.latency_ms
        upd["metadata"] = redact(md)
        if usage:
            upd["usage_details"] = _normalize_usage(usage)
        if error:
            upd["level"] = "ERROR"
            upd["status_message"] = _redact_str(str(error))[:500]
            self.level = "ERROR"
        self.trace._local({
            "event": "observation.end", "observation_id": self.id, "parent_id": self.parent_id,
            "kind": self.kind, "name": self.name, "latency_ms": self.latency_ms,
            "output": upd.get("output"), "metadata": upd.get("metadata"),
            "usage": upd.get("usage_details"), "error": upd.get("status_message"),
        })
        if self._lf is not None:
            self._lf.update(**upd)

    def score(self, name: str, value: Any, comment: Optional[str] = None,
              data_type: Optional[str] = None) -> None:
        """Score this observation (observation-level score in Langfuse)."""
        self.trace.score(name, value, comment=comment, data_type=data_type, observation_id=self.id)


def _normalize_usage(usage: Dict[str, Any]) -> Dict[str, int]:
    """Map common token-usage key names onto Langfuse ``usage_details`` (input/output/total)."""
    out: Dict[str, int] = {}
    aliases = {
        "input": "input", "prompt_tokens": "input", "input_tokens": "input",
        "output": "output", "completion_tokens": "output", "output_tokens": "output",
        "total": "total", "total_tokens": "total",
    }
    for k, v in (usage or {}).items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out[aliases.get(k, k)] = int(v)
    return out


# --------------------------------------------------------------------------- #
# Trace handle
# --------------------------------------------------------------------------- #
class TraceHandle:
    """One trace per agent request. Usable as a context manager or via explicit ``end()``."""

    def __init__(self, tracer: "Tracer", name: str, trace_id: str, session_id: Optional[str],
                 user_id: Optional[str], tags: List[str], lf_root: Any = None,
                 exit_stack: Optional[contextlib.ExitStack] = None):
        self.tracer = tracer
        self.name = name
        self.trace_id = trace_id
        self.session_id = session_id
        self.user_id = user_id
        self.tags = tags
        self._lf_root = lf_root
        self._stack = exit_stack
        self._t0 = time.perf_counter()
        self.ended = False
        self.scores: List[Dict[str, Any]] = []
        self.observations: List[ObservationHandle] = []

    # ---- properties -----------------------------------------------------
    @property
    def langfuse_enabled(self) -> bool:
        return self._lf_root is not None

    @property
    def root_observation_id(self) -> Optional[str]:
        return getattr(self._lf_root, "id", None)

    @property
    def url(self) -> Optional[str]:
        """Langfuse UI URL for this trace (None when Langfuse is not configured)."""
        if not self.langfuse_enabled:
            return None
        try:
            return self.tracer._client.get_trace_url(trace_id=self.trace_id)
        except Exception:
            return None

    def _local(self, rec: Dict[str, Any]) -> None:
        self.tracer._log.write({"trace_id": self.trace_id, **rec})

    # ---- child observations --------------------------------------------
    @contextlib.contextmanager
    def _observation(self, name: str, kind: str, as_type: str, input: Any, metadata: Any,
                     model: Optional[str] = None, model_parameters: Optional[Dict[str, Any]] = None
                     ) -> Iterator[ObservationHandle]:
        cm = None
        lf_obs = None
        parent_id = None
        if self._lf_root is not None:
            try:
                client = self.tracer._client
                kwargs: Dict[str, Any] = dict(name=name, as_type=as_type, input=redact(input),
                                              metadata=redact(metadata))
                if as_type in ("generation", "embedding"):
                    if model:
                        kwargs["model"] = model
                    if model_parameters:
                        kwargs["model_parameters"] = redact(model_parameters)
                # Nest under the currently active observation when it belongs to this trace,
                # otherwise attach explicitly to the trace root (robust across threads).
                if client.get_current_trace_id() == self.trace_id:
                    parent_id = client.get_current_observation_id()
                    cm = client.start_as_current_observation(**kwargs)
                else:
                    parent_id = self.root_observation_id
                    cm = self._lf_root.start_as_current_observation(**kwargs)
                lf_obs = cm.__enter__()
            except Exception as e:
                logger.warning("telemetry start %s failed (ignored): %s", name, e)
                cm, lf_obs = None, None
        obs = ObservationHandle(self, name, kind, lf_obs, parent_id=parent_id)
        self.observations.append(obs)
        self._local({"event": "observation.start", "observation_id": obs.id, "parent_id": parent_id,
                     "kind": kind, "as_type": as_type, "name": name, "model": model,
                     "input": input, "metadata": metadata})
        exc_info = (None, None, None)
        try:
            yield obs
        except BaseException as e:
            exc_info = (type(e), e, e.__traceback__)
            if not obs.ended:
                obs.end(error=f"{type(e).__name__}: {e}")
            raise
        finally:
            if not obs.ended:
                obs.end()
            if cm is not None:
                try:
                    cm.__exit__(*exc_info)
                except Exception as e:  # pragma: no cover
                    logger.warning("telemetry exit %s failed (ignored): %s", name, e)

    def span(self, name: str, input: Any = None, metadata: Any = None, as_type: str = "span"):
        """Context manager for an agent/specialist/tool step.

        ``as_type`` may be "span" (default), "agent", "tool", "chain", "retriever", "guardrail"
        (Langfuse observation types; unknown values fall back to "span").
        """
        if as_type not in {"span", "agent", "tool", "chain", "retriever", "guardrail", "evaluator"}:
            as_type = "span"
        return self._observation(name, as_type, as_type, input, metadata)

    def generation(self, name: str, model: Optional[str] = None, input: Any = None,
                   metadata: Any = None, model_parameters: Optional[Dict[str, Any]] = None):
        """Context manager for an LLM call; ``.end(output=, usage={"input":..,"output":..})``."""
        return self._observation(name, "generation", "generation", input, metadata,
                                 model=model, model_parameters=model_parameters)

    @_safe("trace.event")
    def event(self, name: str, metadata: Any = None, level: Optional[str] = None) -> None:
        """Record a point-in-time event (e.g. 'iteration_budget_exhausted')."""
        self._local({"event": "event", "name": name, "metadata": metadata, "level": level})
        if self._lf_root is not None:
            kw: Dict[str, Any] = {"name": name, "metadata": redact(metadata)}
            if level:
                kw["level"] = level
            self._lf_root.create_event(**kw)

    # ---- scores ---------------------------------------------------------
    @_safe("trace.score")
    def score(self, name: str, value: Any, comment: Optional[str] = None,
              data_type: Optional[str] = None, observation_id: Optional[str] = None,
              metadata: Optional[Dict[str, Any]] = None) -> None:
        """Attach a score to this trace (``Langfuse.create_score(trace_id=...)``).

        ``data_type`` defaults to NUMERIC for numbers, BOOLEAN for bools, CATEGORICAL for str.
        Works after ``end()`` as well (scores are ingested separately from spans).
        """
        if data_type is None:
            if isinstance(value, bool):
                data_type = "BOOLEAN"
            elif isinstance(value, (int, float)):
                data_type = "NUMERIC"
            else:
                data_type = "CATEGORICAL"
        if data_type == "BOOLEAN":
            value = 1.0 if value else 0.0
        elif data_type == "NUMERIC":
            value = float(value)
        else:
            value = str(value)
        comment = _redact_str(comment)[:1000] if comment else None
        rec = {"name": name, "value": value, "data_type": data_type, "comment": comment,
               "observation_id": observation_id, "sent_to_langfuse": False}
        if self.tracer.enabled:
            kw: Dict[str, Any] = dict(name=name, value=value, trace_id=self.trace_id,
                                      data_type=data_type, comment=comment)
            if observation_id and self.langfuse_enabled:
                kw["observation_id"] = observation_id
            if metadata:
                kw["metadata"] = redact(metadata)
            try:
                self.tracer._client.create_score(**kw)
                rec["sent_to_langfuse"] = True
            except Exception as e:
                logger.warning("langfuse create_score failed (ignored): %s", e)
        self.scores.append(rec)
        self._local({"event": "score", **rec})

    # ---- lifecycle ------------------------------------------------------
    @property
    def latency_ms(self) -> float:
        return round((time.perf_counter() - self._t0) * 1000.0, 2)

    @_safe("trace.update")
    def update(self, output: Any = None, metadata: Optional[Dict[str, Any]] = None, **kw: Any) -> None:
        upd: Dict[str, Any] = dict(kw)
        if output is not None:
            upd["output"] = redact(output)
        if metadata is not None:
            upd["metadata"] = redact(metadata)
        self._local({"event": "trace.update", **upd})
        if self._lf_root is not None:
            self._lf_root.update(**upd)

    @_safe("trace.end")
    def end(self, output: Any = None, metadata: Optional[Dict[str, Any]] = None,
            error: Optional[str] = None) -> None:
        if self.ended:
            return
        self.ended = True
        md = dict(metadata or {})
        md["latency_ms"] = self.latency_ms
        upd: Dict[str, Any] = {"metadata": redact(md)}
        if output is not None:
            upd["output"] = redact(output)
        if error:
            upd["level"] = "ERROR"
            upd["status_message"] = _redact_str(str(error))[:500]
        self._local({"event": "trace.end", "name": self.name, "latency_ms": self.latency_ms,
                     "output": upd.get("output"), "error": upd.get("status_message"),
                     "metadata": upd["metadata"]})
        try:
            if self._lf_root is not None:
                self._lf_root.update(**upd)
        finally:
            if self._stack is not None:
                stack, self._stack = self._stack, None
                try:
                    stack.close()
                except Exception as e:  # e.g. OTel context detached in another thread
                    logger.warning("telemetry context close failed (ignored): %s", e)

    def __enter__(self) -> "TraceHandle":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if not self.ended:
            self.end(error=f"{exc_type.__name__}: {exc}" if exc_type else None)
        return False


# --------------------------------------------------------------------------- #
# Tracer
# --------------------------------------------------------------------------- #
class Tracer:
    def __init__(self, config: Optional[TracingConfig] = None, client: Any = None):
        self.config = config or TracingConfig.from_env()
        self._log = LocalTraceLog(self.config.local_log_path)
        self._client = client
        self.init_error: Optional[str] = None
        if self._client is None and self.config.langfuse_enabled:
            try:
                from langfuse import Langfuse

                kw: Dict[str, Any] = dict(public_key=self.config.public_key,
                                          secret_key=self.config.secret_key)
                if self.config.host:
                    kw["base_url"] = self.config.host
                if self.config.release:
                    kw["release"] = self.config.release
                self._client = Langfuse(**kw)
            except Exception as e:
                self.init_error = f"{type(e).__name__}: {e}"
                logger.warning("Langfuse init failed; falling back to local JSONL only: %s", self.init_error)
                self._client = None

    @property
    def enabled(self) -> bool:
        """True when traces/scores are being sent to Langfuse."""
        return self._client is not None

    @property
    def backend(self) -> str:
        return "langfuse" if self.enabled else ("local-jsonl" if self._log.path else "noop")

    def start_trace(self, name: str, session_id: Optional[str] = None, user_id: Optional[str] = None,
                    tags: Optional[List[str]] = None, input: Any = None,
                    metadata: Optional[Dict[str, Any]] = None) -> TraceHandle:
        """Start a trace (root observation of type ``agent``) and return its handle.

        Recommended tags: ``mode:replay|live``, ``llm:<provider>``, ``dataset:<name>``,
        ``planner:deterministic|llm``. Always returns a handle, even if Langfuse fails.
        """
        tags = [str(t)[:200] for t in (tags or [])]
        lf_root = None
        stack = None
        trace_id = uuid.uuid4().hex  # same 32-hex format Langfuse/OTel uses
        if self._client is not None:
            try:
                from langfuse import propagate_attributes

                stack = contextlib.ExitStack()
                lf_root = stack.enter_context(self._client.start_as_current_observation(
                    name=name, as_type="agent", input=redact(input), metadata=redact(metadata)))
                # Trace-level attributes; propagate_attributes values must be short strings.
                small_md = {k: str(v)[:200] for k, v in (metadata or {}).items()
                            if isinstance(v, (str, int, float, bool)) and not _SECRET_KEY_RE.search(str(k))}
                stack.enter_context(propagate_attributes(
                    trace_name=name[:200],
                    session_id=(str(session_id)[:200] if session_id else None),
                    user_id=(str(user_id)[:200] if user_id else None),
                    tags=tags or None,
                    metadata=small_md or None,
                ))
                trace_id = lf_root.trace_id
            except Exception as e:
                logger.warning("Langfuse start_trace failed; continuing with local log only: %s", e)
                if stack is not None:
                    with contextlib.suppress(Exception):
                        stack.close()
                lf_root, stack = None, None
        handle = TraceHandle(self, name, trace_id, session_id, user_id, tags, lf_root, stack)
        self._log.write({"trace_id": trace_id, "event": "trace.start", "name": name,
                         "session_id": session_id, "user_id": user_id, "tags": tags,
                         "backend": self.backend, "input": input, "metadata": metadata})
        return handle

    def langchain_callback(self, handle: Optional[TraceHandle]) -> Any:
        """Langfuse LangChain ``CallbackHandler`` bound to ``handle``'s trace, or ``None``.

        Pass it as ``config={"callbacks": [cb]}`` to LangGraph/LangChain ``invoke``. Returns
        ``None`` when Langfuse is not configured (callers should then pass no callbacks).
        """
        if self._client is None or handle is None or not handle.langfuse_enabled:
            return None
        try:
            from langfuse.langchain import CallbackHandler

            ctx: Dict[str, str] = {"trace_id": handle.trace_id}
            if handle.root_observation_id:
                ctx["parent_span_id"] = handle.root_observation_id
            return CallbackHandler(public_key=self.config.public_key, trace_context=ctx)
        except Exception as e:
            logger.warning("Langfuse LangChain CallbackHandler unavailable: %s", e)
            return None

    def score_trace(self, trace_id: str, name: str, value: Any, comment: Optional[str] = None,
                    data_type: Optional[str] = None) -> None:
        """Score an existing trace by id (e.g. from a separate evaluation process)."""
        h = TraceHandle(self, "score-only", trace_id, None, None, [], None, None)
        h.ended = True
        h.score(name, value, comment=comment, data_type=data_type)

    def trace_url(self, trace_id: str) -> Optional[str]:
        if self._client is None:
            return None
        try:
            return self._client.get_trace_url(trace_id=trace_id)
        except Exception:
            return None

    @_safe("tracer.flush")
    def flush(self) -> None:
        if self._client is not None:
            self._client.flush()

    @_safe("tracer.shutdown")
    def shutdown(self) -> None:
        if self._client is not None:
            self._client.shutdown()


_TRACER: Optional[Tracer] = None
_TRACER_LOCK = threading.Lock()


def get_tracer() -> Tracer:
    """Process-wide tracer singleton (configured from env / ``.env`` on first call)."""
    global _TRACER
    if _TRACER is None:
        with _TRACER_LOCK:
            if _TRACER is None:
                _TRACER = Tracer()
    return _TRACER


def set_tracer(tracer: Optional[Tracer]) -> None:
    """Override/reset the singleton (tests, scripts)."""
    global _TRACER
    _TRACER = tracer


__all__ = [
    "Tracer", "TraceHandle", "ObservationHandle", "TracingConfig", "LocalTraceLog",
    "get_tracer", "set_tracer", "redact",
]
