from __future__ import annotations

import pytest

from reconsider.llm.verdict import parse_verdict


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Some reasoning.\n\nVERDICT: RECONSIDER", "RECONSIDER"),
        ("**Verdict: ENFORCE**\n\nexplanation...", "ENFORCE"),
        ("## Verdict — UNCERTAIN", "UNCERTAIN"),
        ("verdict: align", "ALIGN"),
        # 提到多次时以最后一次为准（prompt要求最后一行写VERDICT）
        ("I considered VERDICT: ENFORCE but...\nVERDICT: RECONSIDER", "RECONSIDER"),
    ],
)
def test_parses_verdict(text, expected):
    assert parse_verdict(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        None,
        "I think the ADR should be reconsidered.",   # 没有"verdict"字样，不猜
        "VERDICT: MAYBE",
        "VERDICT: RECONSIDERED",                      # 不是合法标签
    ],
)
def test_unparseable_returns_none(text):
    assert parse_verdict(text) is None


# ===== 结构化输出 =====

import json

from reconsider.llm.verdict import OUTPUT_SCHEMA, RESPONSE_FORMAT, parse_output


def _answer(**fields):
    base = {"verdict": "ENFORCE", "rationale": "because", "evidence": []}
    base.update(fields)
    return json.dumps(base)


def test_parse_structured_answer():
    ev = [{"type": "commit", "ref": "abc123", "note": "switched CI to npm"}]
    out = parse_output(_answer(verdict="RECONSIDER", rationale="r", evidence=ev))
    assert out == {"verdict": "RECONSIDER", "rationale": "r", "evidence": ev}


def test_empty_evidence_is_fine():
    assert parse_output(_answer())["evidence"] == []


def test_invalid_verdict_in_json_is_unparsed():
    assert parse_output(_answer(verdict="MAYBE"))["verdict"] is None


def test_old_free_text_answers_still_parse():
    out = parse_output("Some reasoning.\n\nVERDICT: ALIGN")
    assert out["verdict"] == "ALIGN" and out["evidence"] == []
    assert out["rationale"].startswith("Some reasoning")


def test_empty_answer():
    assert parse_output("")["verdict"] is None and parse_output(None)["verdict"] is None


def test_schema_is_strict_and_evidence_may_be_empty():
    assert RESPONSE_FORMAT["format"]["strict"] is True
    assert set(OUTPUT_SCHEMA["required"]) == {"verdict", "rationale", "evidence"}
    assert "minItems" not in OUTPUT_SCHEMA["properties"]["evidence"]
    assert "Leave empty" in OUTPUT_SCHEMA["properties"]["evidence"]["description"]
    item = OUTPUT_SCHEMA["properties"]["evidence"]["items"]
    assert item["properties"]["type"]["enum"] == ["commit", "file"]
