"""Provider-configurable LLM layer. Default LLM_PROVIDER=none (deterministic test planner); providers: gemini (langchain-google-genai, GEMINI_API_KEY), anthropic, openai_compatible (e.g. Ollama). Falls back to the
DETERMINISTIC TEST PLANNER when no LLM is configured or reachable (labeled llm_provider='deterministic-test')."""
from __future__ import annotations
import os
import httpx

DEFAULTS = {"base_url": "http://127.0.0.1:11434/v1", "model": "qwen2.5:1.5b"}
GEMINI_DEFAULT_MODEL = "gemini-3.8-flash"  # current Flash model listed by the Gemini API models endpoint (2026-12)


def gemini_key() -> str | None:
    return os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or None


def llm_config() -> dict:
    p = os.getenv("LLM_PROVIDER", "none").strip().lower()
    default_model = GEMINI_DEFAULT_MODEL if p == "gemini" else DEFAULTS["model"]
    return {"provider": p, "model": os.getenv("LLM_MODEL") or default_model,
            "base_url": os.getenv("LLM_BASE_URL", DEFAULTS["base_url"]), "api_key": os.getenv("LLM_API_KEY", "ollama"),
            "max_tokens": int(os.getenv("LLM_MAX_TOKENS", "512")), "timeout": float(os.getenv("LLM_TIMEOUT", "60"))}


def reachable(cfg: dict) -> bool:
    if cfg["provider"] == "anthropic":
        return bool(os.getenv("LLM_API_KEY") or os.getenv("ANTHROPIC_API_KEY"))
    if cfg["provider"] == "gemini":  # no network probe: a missing key -> deterministic fallback
        return bool(gemini_key())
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
    elif cfg["provider"] == "gemini":  # the output limit includes thinking tokens: 2048 cut the 5-camera report short
        from langchain_google_genai import ChatGoogleGenerativeAI
        m = ChatGoogleGenerativeAI(model=cfg["model"], google_api_key=gemini_key(), temperature=0,
                                   max_output_tokens=max(cfg["max_tokens"], 8192), timeout=cfg["timeout"], max_retries=3)
    else:
        from langchain_openai import ChatOpenAI
        m = ChatOpenAI(model=cfg["model"], base_url=cfg["base_url"], api_key=cfg["api_key"], max_tokens=cfg["max_tokens"],
                       timeout=cfg["timeout"], max_retries=1, temperature=0)
    return m, cfg["provider"], cfg["model"]
