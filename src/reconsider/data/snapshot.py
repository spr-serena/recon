from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from reconsider.tools.git_utils import resolve_commit, run_git

@dataclass(frozen=True)   # frozen=True是否要加？代表这个snapshot是immutable的
class Snapshot:
    case_id: str
    repo_path: Path
    adr_path: str
    change_commit: str      # target commit
    cutoff_commit: str      # change_commit的前一个commit；我们的repo history截断点
    adr_text: str           # ADR在cutoff时的正文
    proposed_diff: str      # change_commit具体内容
    

def _repo_name(repository_url: str) -> str:
    """Extract repository name from a GitHub URL."""
    name = repository_url.rstrip("/").split("/")[-1]    # rstrip()是用来去掉url最后可能存在的"/"的，没有就忽略
    if name.endswith(".git"):
        name = name[:-4]
    return name


def _ensure_repo(repository_url: str, repos_dir: Path) -> Path:
    """
    Clone the repository if it is not already cached locally.
    Return the local repository path.
    """
    repos_dir.mkdir(parents=True, exist_ok=True)

    repo_path = repos_dir / _repo_name(repository_url)

    if not (repo_path / ".git").exists():
        # --no-checkout：只下载.git（完整历史），不展开工作区文件。
        # 所有工具都直接从git对象读取cutoff版本，用不到工作区；
        # 这样也避开了Windows上的保留文件名（如nul）和超长路径导致的checkout失败，
        # 并且硬盘上不会出现"最新版本"的文件
        subprocess.run(
            ["git", "clone", "--no-checkout", repository_url, str(repo_path)],
            check=True,
        )

    return repo_path


# commit与commit之间，repo git history不会有变化；因此target commit前一刻的状态就是上一个commit提交后的状态
def _resolve_cutoff(
    repo_path: Path,
    change_commit: str,
    cutoff_config: dict[str, Any],
) -> str:
    """Resolve the historical cutoff for a case."""

    cutoff_type = cutoff_config["type"]

    if cutoff_type == "parent_of_change":
        # ^1 means the first parent.
        # For the current MVP we expect ordinary, non-merge commits.
        return resolve_commit(
            repo_path,
            f"{change_commit}^1",
        )

    raise ValueError(f"Unsupported cutoff type: {cutoff_type}")


def build_snapshot(case_path: Path, repos_dir: Path) -> Snapshot:
    """
    Build a leakage-bounded logical snapshot for one case.

    The repository itself may contain future history, but all historical
    content returned here is explicitly resolved at cutoff_commit.
    """

    with case_path.open("r", encoding="utf-8") as f:
        case = json.load(f)

    repo_path = _ensure_repo(
        case["repository"],
        repos_dir,
    )

    change_commit = resolve_commit(
        repo_path,
        case["change_commit"],
    )

    cutoff_commit = _resolve_cutoff(
        repo_path,
        change_commit,
        case["cutoff"],
    )

    # Read the ADR exactly as it existed immediately before the change.
    adr_text = run_git(
        repo_path,
        "show",
        f"{cutoff_commit}:{case['adr_path']}",
    )

    # The proposed change Δ is the difference between T and the focal commit.
    proposed_diff = run_git(
        repo_path,
        "diff",
        cutoff_commit,
        change_commit,
        "--",
    )

    return Snapshot(
        case_id=case["case_id"],
        repo_path=repo_path,
        adr_path=case["adr_path"],
        change_commit=change_commit,
        cutoff_commit=cutoff_commit,
        adr_text=adr_text,
        proposed_diff=proposed_diff,
    )
