from __future__ import annotations

import json
import re
from typing import Any


VERDICTS: tuple[str, ...] = ("ALIGN", "ENFORCE", "RECONSIDER", "UNCERTAIN")


# ===== 结构化输出 =====
# 最终回答必须符合这个JSON schema（OpenAI Responses API的strict模式保证）。
# strict模式要求所有字段都在required里，所以"evidence可选"的做法是：
# 字段必须有，但可以是空数组；字段说明里告诉模型没有证据就留空。

OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdict": {
            "type": "string",
            "enum": list(VERDICTS),
        },
        "rationale": {
            "type": "string",
            "description": "Why this verdict applies.",
        },
        "evidence": {
            "type": "array",
            "description": (
                "Evidence from the tool results that supports the verdict. "
                "Leave empty if there is none."
            ),
            "items": {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": ["commit", "file"]},
                    "ref": {
                        "type": "string",
                        "description": "A commit SHA, or a repository file path.",
                    },
                    "note": {
                        "type": "string",
                        "description": "What this evidence shows.",
                    },
                },
                "required": ["type", "ref", "note"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["verdict", "rationale", "evidence"],
    "additionalProperties": False,
}

# 直接作为 responses.create(text=...) 的参数
RESPONSE_FORMAT: dict[str, Any] = {
    "format": {
        "type": "json_schema",
        "name": "verdict_report",
        "schema": OUTPUT_SCHEMA,
        "strict": True,
    }
}


def parse_output(text: str | None) -> dict[str, Any]:
    """
    Read a final answer into {"verdict", "rationale", "evidence"}.

    Structured (JSON) answers are read directly. Older free-text answers
    (before structured output) fall back to parse_verdict, with the whole
    text as the rationale and no evidence. verdict is None when nothing
    valid is found, which the report shows as "unparsed".
    """
    if not text:
        return {"verdict": None, "rationale": "", "evidence": []}

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = None

    if isinstance(data, dict):
        verdict = data.get("verdict")
        evidence = data.get("evidence")
        return {
            "verdict": verdict if verdict in VERDICTS else None,
            "rationale": data.get("rationale") or "",
            "evidence": evidence if isinstance(evidence, list) else [],
        }

    return {"verdict": parse_verdict(text), "rationale": text, "evidence": []}


# ===== 旧的自由文本解析（兼容结构化输出之前的结果文件） =====

# 匹配 "VERDICT: RECONSIDER"，也容忍markdown加粗/标题，例如 "**Verdict: ENFORCE**"、"## VERDICT — ALIGN"
_VERDICT_LINE = re.compile(
    r"verdict\W{0,6}(" + "|".join(VERDICTS) + r")\b",
    re.IGNORECASE,
)


def parse_verdict(text: str | None) -> str | None:
    """
    Extract the final verdict label from a free-text answer.

    If several verdict mentions exist, the last one wins. Returns None when
    nothing matches.
    """
    if not text:
        return None

    matches = _VERDICT_LINE.findall(text)
    if not matches:
        return None

    return matches[-1].upper()
