from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from reconsider.data.diff_view import render_proposed_diff
from reconsider.tools.history_tools import is_reachable_from_cutoff
from reconsider.tools.git_utils import run_git
from reconsider.data.snapshot import Snapshot


@dataclass
class Case:
    case_id: str
    case_path: Path         # cases/<id>/case.json
    case: dict
    label: dict

    @property
    def expected_verdict(self) -> str:
        return self.label["expected_verdict"]

    @property
    def repo_name(self) -> str:
        """owner/name, e.g. alphagov/gsp"""
        url = self.case["repository"].rstrip("/")
        if url.endswith(".git"):
            url = url[:-4]
        return "/".join(url.split("/")[-2:])


def load_cases(cases_dir: Path) -> list[Case]:
    """Load every cases/<id>/ folder that has both case.json and label.json."""
    cases = []
    for folder in sorted(p for p in cases_dir.iterdir() if p.is_dir()):
        case_path = folder / "case.json"
        label_path = folder / "label.json"
        if not (case_path.exists() and label_path.exists()):
            continue
        case = json.loads(case_path.read_text(encoding="utf-8"))
        label = json.loads(label_path.read_text(encoding="utf-8"))
        cases.append(
            Case(case_id=case["case_id"], case_path=case_path, case=case, label=label)
        )
    return cases


def select_cases(
    cases: list[Case],
    wanted: list[str],
    exclude: list[str],
) -> list[Case]:
    """wanted == ["all"] keeps everything; exclude always wins."""
    by_id = {c.case_id: c for c in cases}
    if wanted != ["all"]:
        unknown = [w for w in wanted if w not in by_id]
        if unknown:
            raise ValueError(f"Unknown case id(s): {unknown}")
        cases = [by_id[w] for w in wanted]
    unknown = [e for e in exclude if e not in by_id]
    if unknown:
        raise ValueError(f"Unknown case id(s) in --exclude: {unknown}")
    return [c for c in cases if c.case_id not in set(exclude)]


def load_split(cases_dir: Path, name: str) -> list[str]:
    """Case ids of one split ("dev" or "test") from cases/splits.json."""
    path = cases_dir / "splits.json"
    if not path.exists():
        raise ValueError(f"{path} not found")
    splits = json.loads(path.read_text(encoding="utf-8"))
    if name not in splits:
        raise ValueError(f"Unknown split {name!r}. Available: {sorted(splits)}")
    return list(splits[name])


# ===== 数据校验：不调用API，只用git =====

_SHA = re.compile(r"^[0-9a-f]{7,40}$")


@dataclass
class CaseCheck:
    diff_chars: int             # 原始diff长度（heuristic使用）
    rendered_chars: int         # LLM方法看到的处理后diff长度
    omitted_patches: int        # 处理后省略了补丁的文件数
    diff_files: int
    change_parents: int
    evidence_ok: int            # 在cutoff之前可达的pre-change证据数
    evidence_total: int
    problems: list[str] = field(default_factory=list)


def check_case(case: Case, snapshot: Snapshot) -> CaseCheck:
    """
    Sanity-check one case against its repository.

    - the change commit is not a merge commit
    - every known pre-change evidence commit is reachable from the cutoff
    - no future-evidence commit is reachable from the cutoff
    - no future-evidence file exists in the cutoff tree
    (build_snapshot has already checked that the ADR exists at the cutoff.)
    """
    problems = []

    parents = run_git(
        snapshot.repo_path, "rev-list", "--parents", "-n", "1", snapshot.change_commit,
    ).split()[1:]
    if len(parents) != 1:
        problems.append(f"change commit has {len(parents)} parents (merge commit)")

    evidence = case.label.get("known_pre_change_evidence", [])
    evidence_ok = 0
    for sha in evidence:
        try:
            if is_reachable_from_cutoff(snapshot, sha):
                evidence_ok += 1
            else:
                problems.append(f"evidence {sha[:10]} is NOT reachable from the cutoff")
        except ValueError:
            problems.append(f"evidence {sha[:10]} does not exist in the repository")

    cutoff_files = run_git(
        snapshot.repo_path, "ls-tree", "-r", "--name-only", snapshot.cutoff_commit,
    ).splitlines()
    cutoff_basenames = {Path(f).name for f in cutoff_files}

    for item in case.label.get("future_evidence_do_not_expose", []):
        if item.startswith("http"):
            continue    # PR链接无法用git校验，git工具本身也访问不到
        if _SHA.match(item):
            try:
                if is_reachable_from_cutoff(snapshot, item):
                    problems.append(f"future commit {item[:10]} IS reachable from the cutoff")
            except ValueError:
                problems.append(f"future commit {item[:10]} does not exist in the repository")
        elif Path(item).name in cutoff_basenames:
            problems.append(f"future file {item} already exists at the cutoff")

    stat = run_git(
        snapshot.repo_path, "diff", "--name-only", snapshot.cutoff_commit, snapshot.change_commit,
    )
    _, rendered = render_proposed_diff(snapshot.proposed_diff)

    return CaseCheck(
        diff_chars=len(snapshot.proposed_diff),
        rendered_chars=rendered["rendered_chars"],
        omitted_patches=len(rendered["omitted"]),
        diff_files=len([line for line in stat.splitlines() if line]),
        change_parents=len(parents),
        evidence_ok=evidence_ok,
        evidence_total=len(evidence),
        problems=problems,
    )
