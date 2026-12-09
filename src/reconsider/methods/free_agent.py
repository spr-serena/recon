from __future__ import annotations

from reconsider.llm.loop import AgentRunResult, run_tool_loop
from reconsider.llm.prompts import (
    ROLE_AND_INPUTS,
    SHARED_RULES,
    CLARIFICATIONS,
    VERDICT_DEFINITIONS,
    build_case_input,
    build_system_prompt,
)
from reconsider.data.snapshot import Snapshot


METHOD_NAME = "free_agent"


# Baseline：和主agent相同的工具集、任务定义、verdict定义和规则，
# 唯一的区别是没有INVESTIGATION_PROCESS——怎么调查由模型自己决定
SYSTEM_PROMPT = build_system_prompt(
    ROLE_AND_INPUTS,
    VERDICT_DEFINITIONS,
    CLARIFICATIONS,
    SHARED_RULES,
)


def run_free_agent(
    snapshot: Snapshot,
    model: str | None = None,
    max_steps: int = 12,
    verbose: bool = True,
) -> AgentRunResult:
    """Run the free-agent baseline (full tool set, no investigation process)."""

    return run_tool_loop(
        snapshot,
        method=METHOD_NAME,
        system_prompt=SYSTEM_PROMPT,
        user_input=build_case_input(snapshot),
        model=model,
        max_steps=max_steps,
        verbose=verbose,
    )
