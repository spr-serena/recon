"""
Offline tests for the shared LLM loop.

A fake client replays scripted responses, so no API calls are made and no
cloned repository is needed.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from reconsider.tools import registry as tool_registry
from reconsider.llm.loop import run_tool_loop
from reconsider.tools.registry import Tool


def _call(name: str, arguments: dict, call_id: str) -> SimpleNamespace:
    return SimpleNamespace(
        type="function_call",
        name=name,
        arguments=json.dumps(arguments),
        call_id=call_id,
    )


def _response(output: list, text: str = "") -> SimpleNamespace:
    return SimpleNamespace(
        output=output,
        output_text=text,
        usage=SimpleNamespace(input_tokens=10, output_tokens=5, total_tokens=15),
    )


class FakeClient:
    def __init__(self, responses: list[SimpleNamespace]):
        self._responses = list(responses)
        self.requests: list[dict] = []
        self.responses = self   # 让 client.responses.create(...) 可用

    def create(self, **kwargs):
        # 保存当时input的拷贝，因为loop之后还会继续往同一个list里加东西
        self.requests.append({**kwargs, "input": list(kwargs["input"])})
        return self._responses.pop(0)


def _fake_tool(name: str) -> Tool:
    return Tool(
        name=name,
        schema={"type": "function", "name": name, "parameters": {}},
        run=lambda snapshot, args: f"{name} ran with {args}",
    )


@pytest.fixture
def fake_tools(monkeypatch):
    fake = {"tool_a": _fake_tool("tool_a"), "tool_b": _fake_tool("tool_b")}
    monkeypatch.setattr(tool_registry, "TOOLS", fake)
    return fake


def test_runs_allowed_tool_then_returns_final_text(fake_tools):
    client = FakeClient([
        _response([_call("tool_a", {"x": 1}, "c1")]),
        _response([], text="VERDICT: ALIGN"),
    ])

    run = run_tool_loop(
        snapshot=None,
        method="test_method",
        system_prompt="SYS",
        user_input="CASE",
        tool_names=["tool_a"],
        model="fake-model",
        verbose=False,
        client=client,
    )

    assert run.method == "test_method"
    assert run.final_text == "VERDICT: ALIGN"
    assert run.input_tokens == 20 and run.output_tokens == 10

    # 模型只看到被分配的工具
    assert [t["name"] for t in client.requests[0]["tools"]] == ["tool_a"]
    assert client.requests[0]["instructions"] == "SYS"

    # 工具结果被送回给模型
    second_input = client.requests[1]["input"]
    assert second_input[-1]["type"] == "function_call_output"
    assert second_input[-1]["output"] == "tool_a ran with {'x': 1}"


def test_tool_outside_method_tool_set_is_refused(fake_tools):
    client = FakeClient([
        _response([_call("tool_b", {}, "c1")]),
        _response([], text="done"),
    ])

    run = run_tool_loop(
        snapshot=None,
        method="test_method",
        system_prompt="SYS",
        user_input="CASE",
        tool_names=["tool_a"],
        model="fake-model",
        verbose=False,
        client=client,
    )

    output = client.requests[1]["input"][-1]["output"]
    assert output.startswith("ERROR:")
    assert "not available" in output
    assert run.trace[0]["tool_calls"][0]["name"] == "tool_b"


def test_unknown_tool_name_in_config_fails_fast(fake_tools):
    with pytest.raises(ValueError, match="Unknown tool"):
        run_tool_loop(
            snapshot=None,
            method="test_method",
            system_prompt="SYS",
            user_input="CASE",
            tool_names=["typo_tool"],
            verbose=False,
            client=FakeClient([]),
        )


def test_exceeding_max_steps_raises(fake_tools):
    client = FakeClient([
        _response([_call("tool_a", {}, f"c{i}")]) for i in range(3)
    ])

    with pytest.raises(RuntimeError, match="maximum number of steps"):
        run_tool_loop(
            snapshot=None,
            method="test_method",
            system_prompt="SYS",
            user_input="CASE",
            tool_names=["tool_a"],
            max_steps=3,
            verbose=False,
            client=client,
        )


def test_cached_tokens_are_recorded(fake_tools):
    def with_cache(output, text, cached):
        response = _response(output, text)
        response.usage.input_tokens_details = SimpleNamespace(cached_tokens=cached)
        return response

    client = FakeClient([
        with_cache([_call("tool_a", {}, "c1")], "", cached=0),
        with_cache([], "VERDICT: ENFORCE", cached=8),
    ])
    run = run_tool_loop(
        snapshot=None, method="m", system_prompt="S", user_input="C",
        tool_names=["tool_a"], model="fake", verbose=False, client=client,
    )
    assert run.cached_input_tokens == 8
    assert [s["usage"]["cached_input_tokens"] for s in run.trace] == [0, 8]


def test_missing_cache_details_count_as_zero(fake_tools):
    # 默认的 _response 没有 input_tokens_details
    client = FakeClient([_response([], text="done")])
    run = run_tool_loop(
        snapshot=None, method="m", system_prompt="S", user_input="C",
        tool_names=["tool_a"], model="fake", verbose=False, client=client,
    )
    assert run.cached_input_tokens == 0


def test_max_steps_keeps_partial_trace(fake_tools):
    from reconsider.llm.loop import MaxStepsExceeded

    client = FakeClient([_response([_call("tool_a", {}, f"c{i}")]) for i in range(2)])
    with pytest.raises(MaxStepsExceeded) as info:
        run_tool_loop(
            snapshot=None, method="m", system_prompt="S", user_input="C",
            tool_names=["tool_a"], max_steps=2, verbose=False, client=client,
        )
    partial = info.value.partial
    assert partial.status == "error"
    assert partial.steps == 2
    assert partial.input_tokens == 20


def test_schema_is_sent_and_result_fields_are_saved(fake_tools, tmp_path):
    import json as _json
    from pathlib import Path as _Path

    from reconsider.data.snapshot import Snapshot
    from reconsider.llm.loop import save_result
    from reconsider.llm.verdict import RESPONSE_FORMAT

    answer = _json.dumps({
        "verdict": "RECONSIDER",
        "rationale": "basis changed",
        "evidence": [{"type": "commit", "ref": "abc123", "note": "moved to npm"}],
    })
    client = FakeClient([_response([], text=answer)])
    run = run_tool_loop(
        snapshot=None, method="m", system_prompt="S", user_input="C",
        tool_names=["tool_a"], model="fake", verbose=False, client=client,
    )
    assert client.requests[0]["text"] == RESPONSE_FORMAT

    snap = Snapshot("CASE", _Path("."), "adr.md", "c" * 40, "d" * 40, "ADR", "")
    data = _json.loads(save_result(run, snap, tmp_path).read_text(encoding="utf-8"))
    assert data["verdict"] == "RECONSIDER"
    assert data["rationale"] == "basis changed"
    assert data["evidence"][0]["ref"] == "abc123"
    assert data["final_text"] == answer
