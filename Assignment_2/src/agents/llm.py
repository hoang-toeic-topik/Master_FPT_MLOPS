"""Provider-configurable LLM layer. Default LLM_PROVIDER=none (deterministic test planner); e.g. Ollama via openai_compatible is one option. Falls back to the
DETERMINISTIC TEST PLANNER when no LLM is configured or reachable (labeled llm_provider='deterministic-test')."""
from __future__ import annotations
import os
import httpx

DEFAULTS = {"base_url": "http://127.0.0.1:11434/v1", "model": "qwen2.5:1.5b"}


def llm_config() -> dict:
    p = os.getenv("LLM_PROVIDER", "none").strip().lower()
    return {"provider": p, "model": os.getenv("LLM_MODEL", DEFAULTS["model"]),
            "base_url": os.getenv("LLM_BASE_URL", DEFAULTS["base_url"]), "api_key": os.getenv("LLM_API_KEY", "ollama"),
            "max_tokens": int(os.getenv("LLM_MAX_TOKENS", "512")), "timeout": float(os.getenv("LLM_TIMEOUT", "60"))}


def reachable(cfg: dict) -> bool:
    if cfg["provider"] == "anthropic":
        return bool(os.getenv("LLM_API_KEY") or os.getenv("ANTHROPIC_API_KEY"))
    try:
        r = httpx.get(cfg["base_url"].rstrip("/") + "/models", timeout=1.5,
                      headers={"Authorization": f"Bearer {cfg['api_key']}"})
        return r.status_code < 500
    except Exception:
        return False


def build_llm():
    """Returns (chat_model|None, provider_label, model_label)."""
    cfg = llm_config()
    if cfg["provider"] in ("none", "deterministic", "") or not reachable(cfg):
        return None, "deterministic-test", "rule-based-planner (NOT an LLM)"
    if cfg["provider"] == "anthropic":
        from langchain_anthropic import ChatAnthropic
        m = ChatAnthropic(model=cfg["model"], api_key=os.getenv("LLM_API_KEY") or os.getenv("ANTHROPIC_API_KEY"),
                          max_tokens=cfg["max_tokens"], timeout=cfg["timeout"], max_retries=1, temperature=0)
    else:
        from langchain_openai import ChatOpenAI
        m = ChatOpenAI(model=cfg["model"], base_url=cfg["base_url"], api_key=cfg["api_key"], max_tokens=cfg["max_tokens"],
                       timeout=cfg["timeout"], max_retries=1, temperature=0)
    return m, cfg["provider"], cfg["model"]
