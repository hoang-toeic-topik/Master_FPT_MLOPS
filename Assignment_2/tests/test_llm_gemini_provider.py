"""Gemini provider wiring (no network): config/defaults, fallback without key, model construction, content flattening."""
from langchain_core.messages import AIMessage
from src.agents import llm as L
from src.agents.graph import repair_tool_calls, text_of


def test_gemini_default_model_and_label(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini"); monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-not-a-real-key")
    m, provider, model = L.build_llm()
    assert provider == "gemini" and model == L.GEMINI_DEFAULT_MODEL
    assert type(m).__name__ == "ChatGoogleGenerativeAI"
    m.bind_tools(__import__("src.agents.graph", fromlist=["lc_tools"]).lc_tools())  # 7 pydantic tools bind offline


def test_gemini_without_key_falls_back(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False); monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    m, provider, _ = L.build_llm()
    assert m is None and provider == "deterministic-test"


def test_block_content_and_signature_preserved():
    msg = AIMessage(content=[{"type": "text", "text": "hi", "extras": {"signature": "x"}}],
                    tool_calls=[{"name": "get_stream_status", "args": {}, "id": "1", "type": "tool_call"}])
    assert repair_tool_calls(msg) is msg
    assert text_of(msg.content) == "hi"
