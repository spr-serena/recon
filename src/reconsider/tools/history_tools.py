"""
Tools that read commit history, always bounded by the snapshot cutoff.
"""

from __future__ import annotations

import re
import subprocess

from reconsider.data.snapshot import Snapshot
from reconsider.tools.git_utils import resolve_commit, run_git
from reconsider.tools.paging import page_text


# Safety Check - the agent is not peeking into the future
def is_reachable_from_cutoff(
    snapshot: Snapshot,
    commit: str,
) -> bool:
    """
    Return True if commit is the cutoff itself or an ancestor of the cutoff.

    A commit after the cutoff, or on an unrelated branch that is not reachable
    from the cutoff, is not visible inside the snapshot.
    """
    resolved_commit = resolve_commit(snapshot.repo_path, commit)

    result = subprocess.run(
        [
            "git",
            "-C",
            str(snapshot.repo_path),
            "merge-base",
            "--is-ancestor",
            resolved_commit,
            snapshot.cutoff_commit,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    if result.returncode == 0:
        return True

    if result.returncode == 1:
        return False

    raise RuntimeError(
        f"Failed to check ancestry for commit {commit}: "
        f"{result.stderr.strip()}"
    )


def git_show(
    snapshot: Snapshot,
    commit: str,
    path: str | None = None,
    start_line: int = 1,
) -> str:
    """
    Show the message and diff for a historical commit.

    The commit must be visible from the snapshot cutoff. If path is given,
    only that file's part of the diff is shown. Long output is paged; the
    commit message is always on the first page.
    """
    # 目标commit是否存在？若存在，返回commit对象
    resolved_commit = resolve_commit(snapshot.repo_path, commit)

    # 目标commit是否在agent的可观测历史里？
    if not is_reachable_from_cutoff(snapshot, resolved_commit):
        raise ValueError(
            f"Commit {commit} is outside the snapshot boundary."
        )

    args = ["show", "--format=fuller", "--stat", "--patch", resolved_commit]
    if path:
        args += ["--", path.strip().lstrip("/")]

    return page_text(run_git(snapshot.repo_path, *args), start_line)


def git_log(
    snapshot: Snapshot,
    max_count: int = 20,        # 从cutoff T开始沿ancestry往回，最多返回max_count条commit
    grep: str | None = None,    # 在commit message里进行关键词匹配
) -> str:
    """
    List commits reachable from the snapshot cutoff.

    If grep is provided, search commit messages for that text.
    """
    if max_count <= 0:
        raise ValueError("max_count must be greater than 0.")

    args = [
        "log",
        snapshot.cutoff_commit,
        f"--max-count={max_count}",
        "--date=short",
        "--pretty=format:%h\t%ad\t%s",
    ]

    if grep:
        args.extend(
            [
                "--regexp-ignore-case",
                f"--grep={grep}",
            ]
        )

    return run_git(
        snapshot.repo_path,
        *args,
    )


# 在historical commit diffs里面做关键词匹配
def search_history(
    snapshot: Snapshot,
    term: str,
    max_count: int = 20,        # 最多返回max_count个匹配的commit
) -> str:
    """
    Search pre-cutoff commit diffs for a literal text term.

    Returns matching commits and the files changed by those commits.
    The agent can then inspect interesting commits using git_show().
    """
    if not term.strip():
        raise ValueError("Search term cannot be empty.")

    if max_count <= 0:
        raise ValueError("max_count must be greater than 0.")

    # git log -G expects a regex. re.escape() makes the user's term literal.
    pattern = re.escape(term)

    return run_git(
        snapshot.repo_path,
        "log",
        snapshot.cutoff_commit,
        f"--max-count={max_count}",
        "--regexp-ignore-case",
        f"-G{pattern}",
        "--date=short",
        "--pretty=format:%h\t%ad\t%s",
        "--name-only",
    )
