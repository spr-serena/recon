from __future__ import annotations

from reconsider.data.diff_view import render_proposed_diff
from reconsider.data.snapshot import Snapshot


# Prompt积木：每个LLM方法从这里挑选需要的块拼成自己的system prompt
# 共享的块只在这里写一次，保证不同方法之间这部分文字完全一致


ROLE_AND_INPUTS = """
You review proposed code changes against Architecture Decision Records (ADRs).

You are given:

1. An accepted ADR.
2. A proposed change to the repository.
3. The repository's history up to the cutoff, the commit just before the
   proposed change.

Your task is to decide which of the verdicts defined below applies.
"""


VERDICT_DEFINITIONS = """
Key terms:

Decision statement: a commitment the ADR makes.

Decision basis: the reasons the ADR gives for a specific decision statement.

Conflict: the change conflicts with a decision statement if that statement no
longer holds after the change.

Possible verdicts:

ALIGN:
The change does not conflict with any decision statement.

ENFORCE:
The change conflicts with a decision statement. The decision statement's basis
still holds, and the statement still serves that basis.

RECONSIDER:
The change conflicts with a decision statement. Either the decision statement's
basis no longer holds, or the basis still holds but the statement no longer
serves it.

UNCERTAIN:
Either it is unclear whether the change conflicts with a decision statement, or
the change conflicts with a decision statement but neither ENFORCE nor
RECONSIDER can be established.
"""


# 判断细则：对定义的补充说明，所有LLM方法共享
CLARIFICATIONS = """
Clarifications:

1. Expected outcomes of a decision are not decision statements, unless the
   ADR requires them.
2. Requirements and reasons stated as context are part of the basis, not
   decision statements.
3. Every decision statement counts, not only the ADR's central choice.
4. A decision statement's basis must explain why that statement was chosen
   over the alternatives.
5. Take the basis as the ADR states it, including any qualifiers it attaches.
6. A decision statement serves its basis only if it still meets every part of
   that basis, including its qualifiers. If it no longer meets some part, it
   no longer serves its basis.
7. ENFORCE and RECONSIDER must each be shown by the evidence. The absence of
   evidence against a decision statement is not evidence for it. If neither is
   shown, the statement is UNCERTAIN.
8. Judge each conflicting decision statement separately. If any is
   RECONSIDER, the verdict is RECONSIDER. If all are ENFORCE, the verdict is
   ENFORCE. Otherwise, the verdict is UNCERTAIN.
"""


# 只有reconsider（主agent）使用；free_agent不拿到这一块，snapshot_only用SNAPSHOT版
INVESTIGATION_PROCESS = """
Investigation process:

1. List the ADR's decision statements.
2. For each decision statement, decide whether it still holds after the
   proposed change. Every statement counts. If none conflicts, the verdict is
   ALIGN.
3. For each conflicting statement, identify its decision basis: the reasons
   that favor this statement over the alternatives. If a conflicting statement
   has no decision basis, that statement is UNCERTAIN.
4. Investigate repository history using the available Git tools. For each
   conflicting statement with a decision basis, determine:
   (a) does the decision basis still hold?
   (b) does the decision statement still serve that basis? Look for evidence
       that it does and evidence that it does not.
5. Before giving the verdict, check that every condition of that verdict is
   met. If any condition is not met, the verdict is UNCERTAIN.
"""


SHARED_RULES = """
Rules:

- Use only the given inputs and tool results, not anything you may know about
  this repository beyond the cutoff.
- Where possible, cite the evidence your verdict relies on.
"""


# ===== snapshot_only专用 =====
# 只能看cutoff时刻的文件，看不到commit history


SNAPSHOT_ROLE_AND_INPUTS = """
You review proposed code changes against Architecture Decision Records (ADRs).

You are given:

1. An accepted ADR.
2. A proposed change to the repository.
3. The repository's files at the cutoff, the commit just before the proposed
   change.

Your task is to decide which of the verdicts defined below applies.
"""


SNAPSHOT_INVESTIGATION_PROCESS = """
Investigation process:

1. List the ADR's decision statements.
2. For each decision statement, decide whether it still holds after the
   proposed change. Every statement counts. If none conflicts, the verdict is
   ALIGN.
3. For each conflicting statement, identify its decision basis: the reasons
   that favor this statement over the alternatives. If a conflicting statement
   has no decision basis, that statement is UNCERTAIN.
4. Investigate the repository's files using the available file tools. For
   each conflicting statement with a decision basis, determine:
   (a) does the decision basis still hold?
   (b) does the decision statement still serve that basis? Look for evidence
       that it does and evidence that it does not.
5. Before giving the verdict, check that every condition of that verdict is
   met. If any condition is not met, the verdict is UNCERTAIN.
"""


def build_system_prompt(*sections: str) -> str:
    """Join prompt blocks, separated by one blank line."""
    return "\n\n".join(section.strip() for section in sections)


def build_case_input(snapshot: Snapshot) -> str:
    """
    Build the case materials shown to the model.

    This contains materials only, no instructions, so that every method
    receives exactly the same case input.
    """

    # LLM方法看到的是处理后的diff：文件清单完整，部分补丁省略（见diff_view.py）
    proposed_diff, _ = render_proposed_diff(snapshot.proposed_diff)

    return f"""
CASE ID:
{snapshot.case_id}

HISTORICAL CUTOFF:
{snapshot.cutoff_commit}

ACCEPTED ADR AT THE CUTOFF:
===========================
{snapshot.adr_text}

PROPOSED CHANGE:
================
{proposed_diff}
"""
