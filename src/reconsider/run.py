"""
Batch runner: run several methods on several cases in one go.

Examples (from the project root):

    # 不调用API：clone仓库、建snapshot、校验case、看diff大小
    python -m reconsider.run --dry-run

    # 小批量试跑
    python -m reconsider.run --cases 000 004 006 --tag trial

    # 全部case、全部方法；diff超过60000字符的case自动跳过
    python -m reconsider.run --tag first_batch

    # 中途断了，用同一个tag接着跑缺的部分
    python -m reconsider.run --tag first_batch --skip-existing

Then build the report:

    python -m reconsider.report runs/first_batch
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from reconsider.data.cases import Case, check_case, load_cases, load_split, select_cases
from reconsider.llm.loop import (
    DEFAULT_MODEL,
    AgentRunResult,
    MaxStepsExceeded,
    save_result,
    save_trace,
)
from reconsider.methods import METHODS, NO_DIFF_LIMIT, get_method, repeats_for
from reconsider.data.snapshot import Snapshot, build_snapshot


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CASES_DIR = PROJECT_ROOT / "cases"
REPOS_DIR = PROJECT_ROOT / "repos"
RUNS_DIR = PROJECT_ROOT / "runs"

# 检查的是LLM方法看到的处理后diff（见diff_view.py），一般不会超过；作为最后一道保险
DEFAULT_MAX_DIFF_CHARS = 70_000


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m reconsider.run",
        description="Run methods on cases and save results under runs/<tag>/.",
    )
    parser.add_argument(
        "--methods", nargs="+", default=list(METHODS), choices=list(METHODS),
        help="Methods to run (default: all).",
    )
    parser.add_argument(
        "--cases", nargs="+", default=["all"],
        help="Case ids to run, or 'all' (default).",
    )
    parser.add_argument(
        "--split", default=None,
        help="Run only the cases of this split in cases/splits.json (e.g. dev, test).",
    )
    parser.add_argument(
        "--exclude", nargs="+", default=[],
        help="Case ids to leave out.",
    )
    parser.add_argument(
        "--max-diff-chars", type=int, default=DEFAULT_MAX_DIFF_CHARS,
        help=(
            "Skip LLM methods on cases whose rendered diff (as shown to the model) is longer than this many characters "
            f"(default: {DEFAULT_MAX_DIFF_CHARS}). Use 0 to disable."
        ),
    )
    parser.add_argument(
        "--repeats", type=int, default=1,
        help="How many times to run each method on each case (default: 1).",
    )
    parser.add_argument(
        "--tag", default=None,
        help="Name of this batch; results go to runs/<tag>/ (default: timestamp).",
    )
    parser.add_argument("--model", default=None, help="Override RECONSIDER_MODEL.")
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Build snapshots and check cases only; no API calls, nothing saved.",
    )
    parser.add_argument(
        "--skip-existing", action="store_true",
        help="Reuse runs/<tag>/ and only run what has no successful result yet.",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Print every agent step (default: one line per run).",
    )
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    if args.split and args.cases != ["all"]:
        parser.error("use either --split or --cases, not both")
    if args.split:
        try:
            args.cases = load_split(CASES_DIR, args.split)
        except ValueError as exc:
            parser.error(str(exc))
    return args


def _git(*args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(PROJECT_ROOT), *args],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    return result.stdout.strip()


def _prepare_cases(
    cases: list[Case],
    max_diff_chars: int,
) -> tuple[dict[str, Snapshot], dict[str, dict]]:
    """
    Build a snapshot for every case (cloning repositories if needed) and
    decide which cases are included.

    Returns (snapshots of every case that could be built, per-case info for
    the manifest). Cases skipped for a large diff keep their snapshot, because
    methods in NO_DIFF_LIMIT (the heuristics) still run on them.
    """
    snapshots: dict[str, Snapshot] = {}
    info: dict[str, dict] = {}

    for case in cases:
        entry = {
            "repo": case.repo_name,
            "expected_verdict": case.expected_verdict,
            "status": "included",
            "reason": None,
            "diff_chars": None,
            "rendered_chars": None,
            "omitted_patches": None,
            "diff_files": None,
            "evidence_reachable": None,
            "problems": [],
        }
        info[case.case_id] = entry

        print(f"[prepare] {case.case_id} {case.repo_name} ...", flush=True)
        try:
            snapshot = build_snapshot(case.case_path, REPOS_DIR)
            check = check_case(case, snapshot)
        except Exception as exc:
            entry["status"] = "error"
            entry["reason"] = f"{type(exc).__name__}: {exc}"
            continue

        entry["diff_chars"] = check.diff_chars
        entry["rendered_chars"] = check.rendered_chars
        entry["omitted_patches"] = check.omitted_patches
        entry["diff_files"] = check.diff_files
        # label里没有列证据时显示"-"（目前的label只保留了expected_verdict）
        entry["evidence_reachable"] = (
            f"{check.evidence_ok}/{check.evidence_total}" if check.evidence_total else None
        )
        entry["problems"] = check.problems

        snapshots[case.case_id] = snapshot

        if max_diff_chars and check.rendered_chars > max_diff_chars:
            # 只跳过LLM方法；heuristic不受diff大小影响，仍然会跑
            entry["status"] = "skipped"
            entry["reason"] = (
                f"rendered diff too large ({check.rendered_chars} > {max_diff_chars} chars)"
            )

    return snapshots, info


def _print_case_table(info: dict[str, dict]) -> None:
    print()
    print(
        f"{'case':<5} {'repo':<40} {'label':<11} {'raw diff':>10} {'shown':>8} "
        f"{'files':>5} {'omitted':>7} {'evidence':>8}  status"
    )
    for case_id, e in info.items():
        def num(key):
            return "-" if e.get(key) is None else f"{e[key]:,}"
        status = e["status"] + (f" ({e['reason']})" if e["reason"] else "")
        print(
            f"{case_id:<5} {e['repo'][:40]:<40} {e['expected_verdict']:<11} "
            f"{num('diff_chars'):>10} {num('rendered_chars'):>8} {num('diff_files'):>5} "
            f"{num('omitted_patches'):>7} {e['evidence_reachable'] or '-':>8}  {status}"
        )
        for problem in e["problems"]:
            print(f"      ! {problem}")
    print()


def _write_manifest(run_dir: Path, args: argparse.Namespace, info: dict[str, dict]) -> None:
    """
    Record how this batch was run. Re-running with --skip-existing appends
    another invocation and updates the per-case entries.
    """
    manifest_path = run_dir / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else {"tag": run_dir.name, "cases": {}, "invocations": []}
    )
    manifest["cases"].update(info)
    manifest["invocations"].append(
        {
            "started_at": datetime.now().isoformat(timespec="seconds"),
            "git_commit": _git("rev-parse", "HEAD"),
            # 有未commit的改动时为True：这批结果不一定对应git_commit那一版代码
            "git_dirty": bool(_git("status", "--porcelain")),
            "model": args.model or _model_from_env(),
            "methods": args.methods,
            "repeats": args.repeats,
            "max_steps": args.max_steps,
            "max_diff_chars": args.max_diff_chars,
            "split": args.split,
            "requested_cases": args.cases,
            "excluded_cases": args.exclude,
        }
    )
    # report.py需要知道这批用了哪些方法和几次重复
    manifest["methods"] = sorted(
        set(manifest.get("methods", [])) | set(args.methods),
        key=list(METHODS).index,
    )
    manifest["repeats"] = max(manifest.get("repeats", 1), args.repeats)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8",
    )


def _model_from_env() -> str:
    import os
    return os.getenv("RECONSIDER_MODEL", DEFAULT_MODEL)


def _already_done(run_dir: Path, method: str, case_id: str, repeat: int) -> bool:
    result_path = run_dir / method / case_id / f"repeat_{repeat}" / "result.json"
    if not result_path.exists():
        return False
    result = json.loads(result_path.read_text(encoding="utf-8"))
    return result.get("status") == "ok"


def _run_one(
    method: str,
    snapshot: Snapshot,
    args: argparse.Namespace,
) -> AgentRunResult:
    """Run one method on one case; failures become a status='error' result."""
    run_fn = get_method(method)
    try:
        return run_fn(
            snapshot,
            model=args.model,
            max_steps=args.max_steps,
            verbose=args.verbose,
        )
    except MaxStepsExceeded as exc:
        return exc.partial
    except Exception as exc:
        return AgentRunResult(
            method=method,
            final_text="",
            model=args.model or _model_from_env(),
            trace=[],
            input_tokens=0,
            output_tokens=0,
            status="error",
            error=f"{type(exc).__name__}: {exc}",
        )


def main(argv: list[str] | None = None) -> int:
    # 输出被重定向到不支持某些字符的终端编码时，不要因为 ✓ ✗ 之类的符号崩溃
    sys.stdout.reconfigure(errors="replace")
    args = _parse_args(argv)

    cases = select_cases(load_cases(CASES_DIR), args.cases, args.exclude)
    if not cases:
        print("No cases selected.")
        return 1

    snapshots, info = _prepare_cases(cases, args.max_diff_chars)
    _print_case_table(info)

    if args.dry_run:
        print("Dry run: no API calls were made and nothing was saved.")
        return 0

    tag = args.tag or datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = RUNS_DIR / tag
    if run_dir.exists() and not args.skip_existing:
        print(
            f"{run_dir} already exists. Use a different --tag, or pass "
            "--skip-existing to continue that batch."
        )
        return 1
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_manifest(run_dir, args, info)

    jobs = [
        (case_id, method, repeat)
        for case_id in snapshots
        for method in args.methods
        if info[case_id]["status"] == "included" or method in NO_DIFF_LIMIT
        for repeat in range(1, repeats_for(method, args.repeats) + 1)
    ]
    print(f"Running {len(jobs)} job(s) into {run_dir}\n")

    for index, (case_id, method, repeat) in enumerate(jobs, start=1):
        label = f"[{index}/{len(jobs)}] {case_id} {method} repeat {repeat}"

        if args.skip_existing and _already_done(run_dir, method, case_id, repeat):
            print(f"{label}: already done, skipped")
            continue

        snapshot = snapshots[case_id]
        run = _run_one(method, snapshot, args)

        save_trace(run, snapshot, run_dir, repeat=repeat)
        result_path = save_result(run, snapshot, run_dir, repeat=repeat)
        verdict = json.loads(result_path.read_text(encoding="utf-8"))["verdict"]

        if run.status == "ok":
            outcome = verdict or "UNPARSED"
            mark = "✓" if verdict == info[case_id]["expected_verdict"] else "✗"
            print(
                f"{label}: {mark} {outcome} "
                f"(label {info[case_id]['expected_verdict']}, {run.steps} steps, "
                f"{run.input_tokens + run.output_tokens:,} tokens)"
            )
        else:
            print(f"{label}: ERROR {run.error}")

    shown = run_dir.relative_to(PROJECT_ROOT) if run_dir.is_relative_to(PROJECT_ROOT) else run_dir
    print(f"\nDone. Build the report with:\n  python -m reconsider.report {shown}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
