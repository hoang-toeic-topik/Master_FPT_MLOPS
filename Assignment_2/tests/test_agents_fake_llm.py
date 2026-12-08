"""Exercises the real LLM tool-calling path (bind_tools -> routed specialists -> ToolMessages) with a scripted
FAKE chat model. This is a test double, not a real LLM run."""
from typing import Any
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from src.agents.runner import run_agent


class ScriptedChat(BaseChatModel):
    script: list = []
    seen: list = []
    bound: list = []

    @property
    def _llm_type(self): return "scripted-fake"

    def bind_tools(self, tools, **kw):
        self.bound.extend(t.name for t in tools); return self

    def _generate(self, messages, stop=None, run_manager=None, **kw: Any):
        self.seen.append([type(m).__name__ for m in messages])
        return ChatResult(generations=[ChatGeneration(message=self.script.pop(0))])


def call(name, args, i): return {"name": name, "args": args, "id": f"c{i}", "type": "tool_call"}


def test_fake_llm_react_loop_uc1():
    m = ScriptedChat(script=[
        AIMessage(content="", tool_calls=[call("aggregate_detections", {"since": "-30m"}, 1)]),
        AIMessage(content="", tool_calls=[call("get_detection_history", {"camera_id": "CAM02", "since": "-30m", "limit": 5}, 2)]),
        AIMessage(content="CAM02 had the most rice-pest boxes: 54 boxes in 22 frames (2 incidents)."),
    ], seen=[], bound=[])
    r = run_agent("Which camera detected the most rice pests in the last 30 minutes?", llm=m)
    assert set(m.bound) >= {"aggregate_detections", "search_pest_knowledge", "generate_report"}
    assert [t["tool"] for t in r.tool_calls] == ["aggregate_detections", "get_detection_history"]
    assert [t["agent"] for t in r.tool_calls] == ["monitoring", "monitoring"]
    assert "ToolMessage" in m.seen[-1]  # observations were fed back to the model
    assert r.answer.startswith("CAM02 had the most") and r.grounding["grounded"] and r.llm_provider == "injected-test-model"


def test_fake_llm_hallucinated_number_flagged():
    m = ScriptedChat(script=[
        AIMessage(content="", tool_calls=[call("aggregate_detections", {"since": "-30m"}, 1)]),
        AIMessage(content="CAM02 had 999 pests."),
    ], seen=[], bound=[])
    r = run_agent("Which camera detected the most rice pests in the last 30 minutes?", llm=m)
    assert not r.grounding["grounded"] and "999" in r.grounding["unsupported_numbers"] and "Evidence-based summary" in r.answer


def test_fake_llm_malformed_json_tool_call_repaired_and_budget():
    loop = [AIMessage(content='{"name": "get_stream_status", "arguments": {}}') for _ in range(10)]
    m = ScriptedChat(script=loop, seen=[], bound=[])
    r = run_agent("status?", llm=m)
    assert len(r.tool_calls) == 6 and all(t["tool"] == "get_stream_status" for t in r.tool_calls)
    assert any("budget" in s for s in r.steps)


def test_fake_llm_error_degrades_to_deterministic():
    class Broken(ScriptedChat):
        def _generate(self, *a, **k): raise TimeoutError("llm timeout")
    r = run_agent("Generate a monitoring report for all five cameras.", llm=Broken(script=[], seen=[], bound=[]))
    assert any("degrading to deterministic" in s for s in r.steps) and r.structured_report is not None
