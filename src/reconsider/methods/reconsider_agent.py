from __future__ import annotations

from reconsider.llm.loop import AgentRunResult, run_tool_loop
from reconsider.llm.prompts import (
    INVESTIGATION_PROCESS,
    ROLE_AND_INPUTS,
    SHARED_RULES,
    CLARIFICATIONS,
    VERDICT_DEFINITIONS,
    build_case_input,
    build_system_prompt,
)
from reconsider.data.snapshot import Snapshot


METHOD_NAME = "reconsider"


# 主agent：完整工具集 + investigation process
SYSTEM_PROMPT = build_system_prompt(
    ROLE_AND_INPUTS,
    VERDICT_DEFINITIONS,
    CLARIFICATIONS,
    INVESTIGATION_PROCESS,
    SHARED_RULES,
)


def run_agent(
    snapshot: Snapshot,
    model: str | None = None,
    max_steps: int = 12,
    verbose: bool = True,
) -> AgentRunResult:
    """Run the main Reconsider agent (full tool set + investigation process)."""

    return run_tool_loop(
        snapshot,
        method=METHOD_NAME,
        system_prompt=SYSTEM_PROMPT,
        user_input=build_case_input(snapshot),
        model=model,
        max_steps=max_steps,
        verbose=verbose,
    )
