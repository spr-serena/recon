"""
Build the comparison report for one batch.

    python -m reconsider.report runs/<tag>

Writes runs/<tag>/report.md (one table) and runs/<tag>/results.csv
(one row per run). Reads saved results only; never calls the API.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from reconsider.data.cases import load_cases, load_split
from reconsider.methods import NO_DIFF_LIMIT, repeats_for
from reconsider.llm.verdict import VERDICTS


PROJECT_ROOT = Path(__file__).resolve().parents[2]


MAJORITY = "majority"


@dataclass
class Cell:
    """What one method did on one case, over all repeats."""
    status: str                 # ok / error / unparsed / missing / tie / skipped
    verdict: str | None = None  # 多数票的结果（status为ok时）
    votes: int = 0              # 多数票得票数
    repeats: int = 0
    runs: list[dict] = field(default_factory=list)

    @property
    def usable(self) -> bool:
        # tie也算有结果（计入分母，但判为错误）
        return self.status in ("ok", "tie")


def _load_runs(run_dir: Path, method: str, case_id: str, repeats: int) -> list[dict | None]:
    runs = []
    for repeat in range(1, repeats + 1):
        path = run_dir / method / case_id / f"repeat_{repeat}" / "result.json"
        runs.append(json.loads(path.read_text(encoding="utf-8")) if path.exists() else None)
    return runs


def _make_cell(runs: list[dict | None]) -> Cell:
    present = [r for r in runs if r is not None]
    cell = Cell(status="ok", repeats=len(runs), runs=present)
    if len(present) < len(runs):
        cell.status = "missing"
    elif any(r["status"] != "ok" for r in present):
        cell.status = "error"
    elif any(r["verdict"] is None for r in present):
        cell.status = "unparsed"
    else:
        counts = Counter(r["verdict"] for r in present).most_common()
        top_verdict, top_votes = counts[0]
        cell.votes = top_votes
        if len(counts) > 1 and counts[1][1] == top_votes:
            cell.status = "tie"
        else:
            cell.verdict = top_verdict
    return cell


def _cell_text(cell: Cell, expected: str) -> str:
    if cell.status == "skipped":
        return "– skipped"
    if cell.status in ("error", "missing"):
        return f"! {cell.status}"
    if cell.status == "unparsed":
        return "? unparsed"
    if cell.status == "tie":
        votes = ", ".join(f"{v} {n}" for v, n in Counter(r["verdict"] for r in cell.runs).most_common())
        return f"✗ tie ({votes})"
    mark = "✓" if cell.verdict == expected else "✗"
    text = f"{mark} {cell.verdict}"
    if cell.repeats > 1:
        text += f" ({cell.votes}/{cell.repeats})"
    return text


def _human(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.0f}K"
    return str(n)


def build_report(
    run_dir: Path,
    all_labels: list[str] | None = None,
    only_cases: list[str] | None = None,
) -> tuple[str, list[dict]]:
    """
    all_labels: labels of every case in the dataset, used for the majority
    baseline. Defaults to the cases recorded in this batch's manifest.
    only_cases: if given, report only these case ids (e.g. one split).
    """
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    methods: list[str] = manifest["methods"]
    repeats: int = manifest["repeats"]
    case_info: dict[str, dict] = dict(sorted(manifest["cases"].items()))
    if only_cases is not None:
        case_info = {c: e for c, e in case_info.items() if c in set(only_cases)}

    # majority baseline：永远预测整个数据集里最常见的label（不是只看这一批）
    if all_labels is None:
        all_labels = [e["expected_verdict"] for e in case_info.values()]
    majority_label = Counter(all_labels).most_common(1)[0][0]

    columns = [MAJORITY, *methods]
    cells: dict[str, dict[str, Cell]] = {}
    csv_rows: list[dict] = []

    for case_id, info in case_info.items():
        row: dict[str, Cell] = {MAJORITY: Cell(status="ok", verdict=majority_label, votes=1, repeats=1)}
        for method in methods:
            skipped_for_method = info["status"] == "skipped" and method not in NO_DIFF_LIMIT
            if info["status"] == "error" or skipped_for_method:
                # skipped：diff太大被跳过（heuristic不受影响）；error：准备阶段就失败了（如clone失败）
                row[method] = Cell(status="skipped" if skipped_for_method else "error")
                continue
            runs = _load_runs(run_dir, method, case_id, repeats_for(method, repeats))
            row[method] = _make_cell(runs)
            for r in runs:
                if r is None:
                    continue
                csv_rows.append({
                    "case_id": case_id,
                    "repo": info["repo"],
                    "expected_verdict": info["expected_verdict"],
                    "method": method,
                    "repeat": r["repeat"],
                    "status": r["status"],
                    "verdict": r["verdict"],
                    "correct": r["verdict"] == info["expected_verdict"],
                    "steps": r["steps"],
                    "input_tokens": r["input_tokens"],
                    "cached_input_tokens": r["cached_input_tokens"],
                    "output_tokens": r["output_tokens"],
                    "total_tokens": r["total_tokens"],
                    "error": r["error"],
                })
        cells[case_id] = row

    # 只有所有方法都有结果的case才计入准确率；否则方法之间比的不是同一批题
    counted = [
        case_id for case_id, row in cells.items()
        if case_info[case_id]["status"] == "included"
        and all(row[m].usable for m in methods)
    ]

    def not_counted_reason(case_id: str) -> str:
        info = case_info[case_id]
        if info["status"] != "included":
            return f"{info['status']}: {info['reason']}"
        bad = [f"{m}: {cells[case_id][m].status}" for m in methods if not cells[case_id][m].usable]
        return "; ".join(bad)

    # ----- 表格 -----
    header = ["case", "repo", "label", *columns, "counted"]
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
    ]
    for case_id, row in cells.items():
        info = case_info[case_id]
        repo = info["repo"].split("/")[-1][:28]
        lines.append(
            "| " + " | ".join([
                case_id, repo, info["expected_verdict"],
                *(_cell_text(row[c], info["expected_verdict"]) for c in columns),
                "yes" if case_id in counted else "no",
            ]) + " |"
        )

    def summary_row(title: str, values: list[str]) -> str:
        return "| " + " | ".join([f"**{title}**", "", "", *values, ""]) + " |"

    def correct(column: str, case_ids: list[str]) -> int:
        return sum(
            1 for c in case_ids
            if cells[c][column].status == "ok"
            and cells[c][column].verdict == case_info[c]["expected_verdict"]
        )

    n = len(counted)
    acc = []
    for c in columns:
        k = correct(c, counted)
        acc.append(f"{k}/{n} ({k / n:.0%})" if n else "–")
    lines.append(summary_row(f"accuracy (counted cases: {n})", acc))

    for verdict in VERDICTS:
        ids = [c for c in counted if case_info[c]["expected_verdict"] == verdict]
        if ids:
            lines.append(summary_row(
                f"&nbsp;&nbsp;{verdict} (n={len(ids)})",
                [f"{correct(c, ids)}/{len(ids)}" for c in columns],
            ))

    status_counts = ["–"]
    tokens_total = ["–"]
    tokens_split = ["–"]
    for m in methods:
        statuses = Counter(cells[c][m].status for c in cells)
        status_counts.append(
            f"{statuses['skipped']} / {statuses['error'] + statuses['missing']} / {statuses['unparsed']}"
        )
        runs = [r for c in cells for r in cells[c][m].runs]
        total_in = sum(r["input_tokens"] for r in runs)
        total_cached = sum(r["cached_input_tokens"] for r in runs)
        total_out = sum(r["output_tokens"] for r in runs)
        tokens_total.append(_human(total_in + total_out))
        tokens_split.append(f"{_human(total_in)} / {_human(total_cached)} / {_human(total_out)}")
    lines.append(summary_row("skipped / error / unparsed", status_counts))
    lines.append(summary_row("tokens (total)", tokens_total))
    lines.append(summary_row("tokens (input / cached / output)", tokens_split))

    # ----- 表格下方的说明 -----
    invocation = manifest["invocations"][-1]
    notes = [
        "",
        f"- majority = always predict **{majority_label}** (most common label among all {len(all_labels)} cases).",
        "- Only cases where every method has a result are counted; a tie between repeats counts as wrong.",
        f"- repeats per LLM method: {repeats}" + ("; cells show majority vote (votes/repeats)." if repeats > 1 else ".")
        + (" Heuristics are deterministic and run once." if any(repeats_for(m, repeats) != repeats for m in methods) else ""),
        f"- model: {invocation['model']}; git commit: {invocation['git_commit'][:10]}"
        + (" (uncommitted changes present)" if invocation["git_dirty"] else ""),
    ]
    not_counted = [c for c in cells if c not in counted]
    if not_counted:
        notes.append("- Not counted: " + "; ".join(f"{c} ({not_counted_reason(c)})" for c in not_counted))

    title = f"# Report: {run_dir.name}\n\n"
    return title + "\n".join(lines) + "\n" + "\n".join(notes) + "\n", csv_rows


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(prog="python -m reconsider.report")
    parser.add_argument("run_dir", type=Path, help="A batch directory, e.g. runs/first_batch")
    parser.add_argument(
        "--split", default=None,
        help="Report only the cases of this split in cases/splits.json (e.g. dev, test).",
    )
    args = parser.parse_args(argv)

    if not (args.run_dir / "manifest.json").exists():
        print(f"No manifest.json in {args.run_dir}")
        return 1

    all_labels = [c.expected_verdict for c in load_cases(PROJECT_ROOT / "cases")]
    only_cases = load_split(PROJECT_ROOT / "cases", args.split) if args.split else None
    report, csv_rows = build_report(args.run_dir, all_labels=all_labels or None, only_cases=only_cases)

    # 按split生成的报告单独存一份（report_dev.md），不覆盖完整的report.md
    suffix = f"_{args.split}" if args.split else ""
    if args.split:
        report = report.replace(
            f"# Report: {args.run_dir.name}", f"# Report: {args.run_dir.name} ({args.split} split)", 1,
        )
    report_path = args.run_dir / f"report{suffix}.md"
    csv_path = args.run_dir / f"results{suffix}.csv"

    report_path.write_text(report, encoding="utf-8")
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "case_id", "repo", "expected_verdict", "method", "repeat", "status",
            "verdict", "correct", "steps", "input_tokens", "cached_input_tokens",
            "output_tokens", "total_tokens", "error",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    print(report)
    print(f"Saved {report_path} and {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
