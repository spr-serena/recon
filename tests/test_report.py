"""
Report logic on a synthetic batch directory (no API, no repositories).
"""

from __future__ import annotations

import json
from pathlib import Path

from reconsider.report import build_report


METHODS = ["reconsider", "free_agent", "snapshot_only"]


def _result(verdict, status="ok", repeat=1, tokens=(100, 40, 10)):
    inp, cached, out = tokens
    return {
        "status": status,
        "error": None if status == "ok" else "boom",
        "verdict": verdict,
        "repeat": repeat,
        "steps": 3,
        "input_tokens": inp,
        "cached_input_tokens": cached,
        "output_tokens": out,
        "total_tokens": inp + out,
    }


def _make_batch(tmp_path: Path, cases: dict, results: dict, repeats: int = 1) -> Path:
    run_dir = tmp_path / "batch"
    run_dir.mkdir()
    manifest = {
        "tag": "batch",
        "methods": METHODS,
        "repeats": repeats,
        "cases": cases,
        "invocations": [{"model": "fake", "git_commit": "0" * 40, "git_dirty": False}],
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    for (method, case_id, repeat), result in results.items():
        path = run_dir / method / case_id / f"repeat_{repeat}"
        path.mkdir(parents=True)
        (path / "result.json").write_text(json.dumps(result), encoding="utf-8")
    return run_dir


def _case(label, status="included", reason=None):
    return {"repo": "org/repo", "expected_verdict": label, "status": status, "reason": reason}


def _row(report: str, case_id: str) -> list[str]:
    for line in report.splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if cells and cells[0] == case_id:
            return cells
    raise AssertionError(f"row {case_id} not found")


def _summary(report: str, title_start: str) -> list[str]:
    for line in report.splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if cells and cells[0].startswith(f"**{title_start}"):
            return cells
    raise AssertionError(f"summary row {title_start} not found")


def test_counted_cases_and_accuracy(tmp_path):
    cases = {
        "000": _case("RECONSIDER"),
        "001": _case("ENFORCE"),
        "002": _case("RECONSIDER", status="skipped", reason="diff too large"),
        "003": _case("UNCERTAIN"),
    }
    results = {}
    for m in METHODS:
        results[(m, "000", 1)] = _result("RECONSIDER")
        results[(m, "001", 1)] = _result("ENFORCE" if m != "free_agent" else "RECONSIDER")
        results[(m, "003", 1)] = _result("UNCERTAIN")
    # free_agent 在 003 上出错 → 003 对所有方法都不计入
    results[("free_agent", "003", 1)] = _result(None, status="error")

    report, csv_rows = build_report(_make_batch(tmp_path, cases, results))

    # 表头: case repo label majority reconsider free_agent snapshot_only counted
    assert _row(report, "000")[-1] == "yes"
    assert _row(report, "002")[3:7] == ["✓ RECONSIDER", "– skipped", "– skipped", "– skipped"]
    assert _row(report, "002")[-1] == "no"
    assert _row(report, "003")[5] == "! error"
    assert _row(report, "003")[-1] == "no"

    acc = _summary(report, "accuracy")
    assert acc[0] == "**accuracy (counted cases: 2)**"
    # majority 预测 RECONSIDER（数据集中最常见）
    assert acc[3:7] == ["1/2 (50%)", "2/2 (100%)", "1/2 (50%)", "2/2 (100%)"]

    assert _summary(report, "skipped / error / unparsed")[4:7] == ["1 / 0 / 0", "1 / 1 / 0", "1 / 0 / 0"]
    assert "Not counted: 002 (skipped: diff too large); 003 (free_agent: error)" in report

    # csv：每次运行一行（skipped的case没有运行）
    assert len(csv_rows) == 9


def test_tokens_rows(tmp_path):
    cases = {"000": _case("ENFORCE")}
    results = {(m, "000", 1): _result("ENFORCE", tokens=(1_500_000, 500_000, 20_000)) for m in METHODS}
    report, _ = build_report(_make_batch(tmp_path, cases, results))
    assert _summary(report, "tokens (total)")[4] == "1.5M"
    assert _summary(report, "tokens (input")[4] == "1.5M / 500K / 20K"


def test_repeats_majority_vote_and_tie(tmp_path):
    cases = {"000": _case("RECONSIDER")}
    results = {}
    for m in METHODS:
        for k, v in enumerate(["RECONSIDER", "ENFORCE", "RECONSIDER"], start=1):
            results[(m, "000", k)] = _result(v, repeat=k)
    # snapshot_only：三次各不相同 → tie
    for k, v in enumerate(["RECONSIDER", "ENFORCE", "UNCERTAIN"], start=1):
        results[("snapshot_only", "000", k)] = _result(v, repeat=k)

    report, _ = build_report(_make_batch(tmp_path, cases, results, repeats=3))
    row = _row(report, "000")
    assert row[4] == "✓ RECONSIDER (2/3)"
    assert row[6].startswith("✗ tie")
    assert row[-1] == "yes"     # tie 计入分母，但算错
    assert _summary(report, "accuracy")[6] == "0/1 (0%)"


def test_unparsed_is_not_counted(tmp_path):
    cases = {"000": _case("ENFORCE")}
    results = {(m, "000", 1): _result("ENFORCE") for m in METHODS}
    results[("reconsider", "000", 1)] = _result(None)
    report, _ = build_report(_make_batch(tmp_path, cases, results))
    assert _row(report, "000")[4] == "? unparsed"
    assert _row(report, "000")[-1] == "no"


def test_heuristic_runs_on_skipped_cases_once_and_majority_uses_all_labels(tmp_path):
    methods = ["reconsider", "heuristic"]
    cases = {
        "000": _case("ENFORCE"),
        "002": _case("RECONSIDER", status="skipped", reason="diff too large"),
    }
    results = {
        ("reconsider", "000", 1): _result("ENFORCE"),
        ("reconsider", "000", 2): _result("ENFORCE", repeat=2),
        # heuristic是确定性的：repeats=2 时也只有 repeat_1
        ("heuristic", "000", 1): _result("UNCERTAIN"),
        ("heuristic", "002", 1): _result("RECONSIDER"),
    }
    run_dir = _make_batch(tmp_path, cases, results, repeats=2)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest["methods"] = methods
    (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    report, _ = build_report(run_dir, all_labels=["RECONSIDER", "RECONSIDER", "ENFORCE"])

    # 表头: case repo label majority reconsider heuristic counted
    assert _row(report, "000")[3:6] == ["✗ RECONSIDER", "✓ ENFORCE (2/2)", "✗ UNCERTAIN"]
    assert _row(report, "002")[4:6] == ["– skipped", "✓ RECONSIDER"]
    assert _row(report, "002")[-1] == "no"
    assert "most common label among all 3 cases" in report


def test_only_cases_filters_the_report(tmp_path):
    cases = {"000": _case("ENFORCE"), "001": _case("RECONSIDER")}
    results = {(m, c, 1): _result("ENFORCE") for m in METHODS for c in cases}
    report, rows = build_report(_make_batch(tmp_path, cases, results), only_cases=["000"])
    assert "| 000 |" in report and "| 001 |" not in report
    assert {r["case_id"] for r in rows} == {"000"}
    assert "accuracy (counted cases: 1)" in report


def test_load_split_reads_splits_json(tmp_path):
    import pytest
    from reconsider.data.cases import load_split
    (tmp_path / "splits.json").write_text('{"dev": ["000"], "test": ["001", "002"]}', encoding="utf-8")
    assert load_split(tmp_path, "dev") == ["000"]
    assert load_split(tmp_path, "test") == ["001", "002"]
    with pytest.raises(ValueError, match="Unknown split"):
        load_split(tmp_path, "train")


def test_project_splits_cover_every_case_once():
    import json as _json
    root = Path(__file__).resolve().parents[1] / "cases"
    splits = _json.loads((root / "splits.json").read_text(encoding="utf-8"))
    ids = sorted(p.name for p in root.iterdir() if p.is_dir())
    assert sorted(splits["dev"] + splits["test"]) == ids
