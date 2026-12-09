"""
Offline checks that free_agent differs from the main agent only by the
investigation process.
"""

from __future__ import annotations

import inspect
from pathlib import Path

from reconsider.llm import prompts
from reconsider.methods import free_agent, reconsider_agent, snapshot_only
from reconsider.data.snapshot import Snapshot
from reconsider.tools.registry import ALL_TOOL_NAMES, SNAPSHOT_TOOL_NAMES


def _fake_snapshot() -> Snapshot:
    return Snapshot(
        case_id="CASE",
        repo_path=Path("."),
        adr_path="adr.md",
        change_commit="c" * 40,
        cutoff_commit="d" * 40,
        adr_text="ADR TEXT",
        proposed_diff=(
            "diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n"
            "@@ -1 +1 @@\n-old line\n+DIFF TEXT\n"
        ),
    )


def test_shared_blocks_appear_in_both_prompts():
    for block in (
        prompts.ROLE_AND_INPUTS,
        prompts.VERDICT_DEFINITIONS,
        prompts.CLARIFICATIONS,
        prompts.SHARED_RULES,
    ):
        assert block.strip() in reconsider_agent.SYSTEM_PROMPT
        assert block.strip() in free_agent.SYSTEM_PROMPT


def test_only_main_agent_gets_investigation_process():
    process = prompts.INVESTIGATION_PROCESS.strip()
    assert process in reconsider_agent.SYSTEM_PROMPT
    assert "Investigation process" not in free_agent.SYSTEM_PROMPT


def test_free_agent_is_main_agent_minus_process():
    without_process = reconsider_agent.SYSTEM_PROMPT.replace(
        prompts.INVESTIGATION_PROCESS.strip() + "\n\n", ""
    )
    assert without_process == free_agent.SYSTEM_PROMPT


def test_case_input_has_materials_and_no_instructions():
    case_input = prompts.build_case_input(_fake_snapshot())
    for material in ("CASE", "d" * 40, "ADR TEXT", "DIFF TEXT"):
        assert material in case_input
    for instruction in ("Review the proposed change", "investigate", "verdict"):
        assert instruction.lower() not in case_input.lower()


def test_both_methods_use_full_tool_set_by_default():
    # 两个方法都没有传tool_names，所以都用run_tool_loop的默认值ALL_TOOL_NAMES
    for run_fn in (reconsider_agent.run_agent, free_agent.run_free_agent):
        assert "tool_names" not in inspect.getsource(run_fn)
    assert set(ALL_TOOL_NAMES) == {
        "read_file", "list_files", "grep_snapshot", "show_proposed_patch",
        "git_show", "git_log", "search_history",
    }


# ===== snapshot_only =====

HISTORY_TOOL_NAMES = {"git_show", "git_log", "search_history"}


def test_snapshot_only_has_no_history_tools():
    assert set(SNAPSHOT_TOOL_NAMES) == {"read_file", "list_files", "grep_snapshot", "show_proposed_patch"}
    assert not HISTORY_TOOL_NAMES & set(SNAPSHOT_TOOL_NAMES)
    # 所有工具 = snapshot工具 + history工具，没有遗漏
    assert set(ALL_TOOL_NAMES) == set(SNAPSHOT_TOOL_NAMES) | HISTORY_TOOL_NAMES
    assert "tool_names=SNAPSHOT_TOOL_NAMES" in inspect.getsource(
        snapshot_only.run_snapshot_only
    )


def test_snapshot_only_prompt_blocks():
    prompt = snapshot_only.SYSTEM_PROMPT
    # 共享的块
    assert prompts.VERDICT_DEFINITIONS.strip() in prompt
    assert prompts.CLARIFICATIONS.strip() in prompt
    assert prompts.SHARED_RULES.strip() in prompt
    # snapshot版的块
    assert prompts.SNAPSHOT_ROLE_AND_INPUTS.strip() in prompt
    assert prompts.SNAPSHOT_INVESTIGATION_PROCESS.strip() in prompt
    # 不应出现history版的块
    assert prompts.ROLE_AND_INPUTS.strip() not in prompt
    assert prompts.INVESTIGATION_PROCESS.strip() not in prompt
    assert "history" not in prompt.lower()
    # cutoff被描述为"the commit just before the proposed change"，这只是说明snapshot是哪个版本，
    # 允许出现"commit"；但不能提到任何history工具
    for tool in HISTORY_TOOL_NAMES:
        assert tool not in prompt


def test_snapshot_only_mirrors_main_agent_structure():
    # 把snapshot版的两块换回history版，就应该得到主agent的prompt
    swapped = snapshot_only.SYSTEM_PROMPT.replace(
        prompts.SNAPSHOT_ROLE_AND_INPUTS.strip(), prompts.ROLE_AND_INPUTS.strip()
    ).replace(
        prompts.SNAPSHOT_INVESTIGATION_PROCESS.strip(),
        prompts.INVESTIGATION_PROCESS.strip(),
    )
    assert swapped == reconsider_agent.SYSTEM_PROMPT
