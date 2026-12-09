from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from reconsider.data.snapshot import Snapshot
from reconsider.tools.registry import ALL_TOOL_NAMES, get_tools
from reconsider.llm.verdict import RESPONSE_FORMAT, parse_output


load_dotenv()


DEFAULT_MODEL = "gpt-6-luna"

# trace里每个工具结果只保留前这么多字符；模型本身拿到的是完整结果
TRACE_PREVIEW_CHARS = 4000


@dataclass
class AgentRunResult:
    method: str
    final_text: str
    model: str
    trace: list[dict]
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int = 0    # input_tokens里命中prompt cache的部分（已包含在input_tokens中）
    status: str = "ok"              # "ok" 或 "error"
    error: str | None = None

    @property
    def steps(self) -> int:
        return len(self.trace)


class MaxStepsExceeded(RuntimeError):
    """
    Raised when the model keeps calling tools past max_steps.

    The partial run is attached so the trace can still be saved and audited.
    """

    def __init__(self, message: str, partial: AgentRunResult):
        super().__init__(message)
        self.partial = partial


def _cached_tokens(usage: Any) -> int:
    """Read usage.input_tokens_details.cached_tokens if the API returned it."""
    details = getattr(usage, "input_tokens_details", None)
    return getattr(details, "cached_tokens", None) or 0


def run_tool_loop(
    snapshot: Snapshot,
    *,
    method: str,
    system_prompt: str,
    user_input: str,
    tool_names: tuple[str, ...] | list[str] = ALL_TOOL_NAMES,
    model: str | None = None,
    max_steps: int = 12,
    verbose: bool = True,
    client: Any | None = None,
) -> AgentRunResult:
    """
    Run the LLM + Git-tool loop until the model produces a final answer.

    Every LLM-based method (the main agent and the LLM baselines) goes through
    this function, so they differ only in system_prompt, user_input and
    tool_names. The model can only execute tools listed in tool_names.
    """

    # client参数主要是给测试用的：可以传入一个假的client，不真正调用API
    if client is None:
        client = OpenAI()

    if model is None:
        model = os.getenv("RECONSIDER_MODEL", DEFAULT_MODEL)

    tools = get_tools(tool_names)
    allowed_tools = {tool.name: tool for tool in tools}
    tool_schemas = [tool.schema for tool in tools]

    input_items: list[Any] = [
        {
            "role": "user",
            "content": user_input,
        }
    ]

    total_input_tokens = 0
    total_output_tokens = 0
    total_cached_tokens = 0
    trace = []

    def _print_total() -> None:
        if verbose:
            print(
                f"\nTOTAL RUN USAGE: "
                f"input={total_input_tokens} "
                f"(cached={total_cached_tokens}), "
                f"output={total_output_tokens}, "
                f"total={total_input_tokens + total_output_tokens}"
            )

    for step in range(max_steps):
        response = client.responses.create(
            model=model,
            instructions=system_prompt,
            input=input_items,
            tools=tool_schemas,
            # 最终回答必须是符合OUTPUT_SCHEMA的JSON（verdict / rationale / evidence）
            text=RESPONSE_FORMAT,
        )

        usage = None

        if response.usage:
            cached = _cached_tokens(response.usage)
            total_input_tokens += response.usage.input_tokens
            total_output_tokens += response.usage.output_tokens
            total_cached_tokens += cached

            usage = {
                "input_tokens": response.usage.input_tokens,
                "cached_input_tokens": cached,
                "output_tokens": response.usage.output_tokens,
                "total_tokens": response.usage.total_tokens,
            }

        if verbose:
            print(f"\n===== STEP {step + 1} =====")

            if usage:
                print(
                    f"Tokens: "
                    f"input={usage['input_tokens']} "
                    f"(cached={usage['cached_input_tokens']}), "
                    f"output={usage['output_tokens']}, "
                    f"total={usage['total_tokens']}"
                )

        step_trace = {
            "step": step + 1,
            "usage": usage,
            "tool_calls": [],
        }

        # Keep everything the model generated this turn.
        #
        # This is important because response.output may contain:
        # - normal assistant messages
        # - reasoning items
        # - function calls
        #
        # The next model call needs that context.
        input_items.extend(response.output)

        # 在模型的response.output里找出所有的函数调用object
        tool_calls = [
            item
            for item in response.output
            if item.type == "function_call"
        ]

        # If the model requested no tools, it has finished its investigation.
        # FINAL RESULT
        if not tool_calls:
            trace.append(step_trace)
            _print_total()

            return AgentRunResult(
                method=method,
                final_text=response.output_text,
                model=model,
                trace=trace,
                input_tokens=total_input_tokens,
                output_tokens=total_output_tokens,
                cached_input_tokens=total_cached_tokens,
            )

        for tool_call in tool_calls:
            if verbose:
                print(
                    f"[TOOL CALL] {tool_call.name}"
                    f"({tool_call.arguments})"
                )

            tool_trace = {
                "name": tool_call.name,
                "call_id": tool_call.call_id,
                "arguments": None,
                "result_chars": None,
                "result_preview": None,
                "truncated": None,
            }

            try:
                # type(tool_call.arguments) == str
                arguments = json.loads(tool_call.arguments)

                tool_trace["arguments"] = arguments

                # 只允许执行这个方法被分配到的工具；
                # 例如snapshot-only baseline即使"猜出"了git_log这个名字也调用不了
                tool = allowed_tools.get(tool_call.name)
                if tool is None:
                    raise ValueError(
                        f"Tool {tool_call.name!r} is not available to this method."
                    )

                result = tool.run(snapshot, arguments)

            except Exception as exc:
                # Tool failure should not crash the entire agent.
                # Return the error to the model so it can recover.
                result = (
                    f"ERROR: {type(exc).__name__}: {exc}"
                )

            tool_trace["result_chars"] = len(result)
            tool_trace["result_preview"] = result[:TRACE_PREVIEW_CHARS]
            tool_trace["truncated"] = len(result) > TRACE_PREVIEW_CHARS

            step_trace["tool_calls"].append(tool_trace)

            if verbose:
                print(
                    f"[TOOL RESULT] {tool_call.name}: "
                    f"{len(result)} characters returned"
                )

            input_items.append(
                {
                    "type": "function_call_output",
                    "call_id": tool_call.call_id,
                    "output": result,
                }
            )

        trace.append(step_trace)

    _print_total()
    message = f"Agent exceeded the maximum number of steps ({max_steps})."
    # 把已经跑完的部分一起带出去，调用方仍然可以保存trace用于审核
    raise MaxStepsExceeded(
        message,
        partial=AgentRunResult(
            method=method,
            final_text="",
            model=model,
            trace=trace,
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
            cached_input_tokens=total_cached_tokens,
            status="error",
            error=message,
        ),
    )


# 每个方法的输出放在 runs_dir/<method>/<case_id>/ 下，不同方法不会互相覆盖；
# 批量运行时runs_dir是runs/<tag>，并且每次重复运行放在 repeat_<k>/ 子目录里
def case_run_dir(
    runs_dir: Path,
    method: str,
    case_id: str,
    repeat: int | None = None,
) -> Path:
    path = runs_dir / method / case_id
    if repeat is not None:
        path = path / f"repeat_{repeat}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_trace(
    run: AgentRunResult,
    snapshot: Snapshot,
    runs_dir: Path,
    repeat: int | None = None,
) -> Path:
    """Save one agent run trace to disk as JSON."""

    trace_path = (
        case_run_dir(runs_dir, run.method, snapshot.case_id, repeat)
        / "trace.json"
    )

    trace_data = {
        "case_id": snapshot.case_id,
        "method": run.method,
        "model": run.model,
        "status": run.status,
        "input_tokens": run.input_tokens,
        "cached_input_tokens": run.cached_input_tokens,
        "output_tokens": run.output_tokens,
        "total_tokens": run.input_tokens + run.output_tokens,
        "steps": run.trace,
    }

    with trace_path.open("w", encoding="utf-8") as f:
        json.dump(
            trace_data,
            f,
            indent=2,
            ensure_ascii=False,
        )

    return trace_path


def save_result(
    run: AgentRunResult,
    snapshot: Snapshot,
    runs_dir: Path,
    repeat: int | None = None,
) -> Path:
    """Save the final result of one agent run (including the parsed verdict)."""

    parsed = parse_output(run.final_text)

    result_path = (
        case_run_dir(runs_dir, run.method, snapshot.case_id, repeat)
        / "result.json"
    )

    result_data = {
        "case_id": snapshot.case_id,
        "method": run.method,
        "model": run.model,
        "change_commit": snapshot.change_commit,
        "cutoff_commit": snapshot.cutoff_commit,
        "repeat": repeat,
        "status": run.status,
        "error": run.error,
        "verdict": parsed["verdict"],
        "rationale": parsed["rationale"],
        "evidence": parsed["evidence"],
        "steps": run.steps,
        "input_tokens": run.input_tokens,
        "cached_input_tokens": run.cached_input_tokens,
        "output_tokens": run.output_tokens,
        "total_tokens": run.input_tokens + run.output_tokens,
        "final_text": run.final_text,
    }

    with result_path.open("w", encoding="utf-8") as f:
        json.dump(
            result_data,
            f,
            indent=2,
            ensure_ascii=False,
        )

    return result_path
