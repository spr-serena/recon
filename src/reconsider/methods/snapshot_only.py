from __future__ import annotations

from reconsider.llm.loop import AgentRunResult, run_tool_loop
from reconsider.llm.prompts import (
    SHARED_RULES,
    SNAPSHOT_INVESTIGATION_PROCESS,
    SNAPSHOT_ROLE_AND_INPUTS,
    CLARIFICATIONS,
    VERDICT_DEFINITIONS,
    build_case_input,
    build_system_prompt,
)
from reconsider.data.snapshot import Snapshot
from reconsider.tools.registry import SNAPSHOT_TOOL_NAMES


METHOD_NAME = "snapshot_only"


# Baseline：有完整的investigation process（snapshot版），
# 但只能用读cutoff文件树的工具，拿不到commit history
SYSTEM_PROMPT = build_system_prompt(
    SNAPSHOT_ROLE_AND_INPUTS,
    VERDICT_DEFINITIONS,
    CLARIFICATIONS,
    SNAPSHOT_INVESTIGATION_PROCESS,
    SHARED_RULES,
)


def run_snapshot_only(
    snapshot: Snapshot,
    model: str | None = None,
    max_steps: int = 12,
    verbose: bool = True,
) -> AgentRunResult:
    """Run the snapshot-only baseline (snapshot tools + investigation process)."""

    return run_tool_loop(
        snapshot,
        method=METHOD_NAME,
        system_prompt=SYSTEM_PROMPT,
        user_input=build_case_input(snapshot),
        tool_names=SNAPSHOT_TOOL_NAMES,
        model=model,
        max_steps=max_steps,
        verbose=verbose,
    )
