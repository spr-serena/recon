"""
Tools that only read the repository as it existed at the cutoff (the git
object store, never the working tree) and the proposed change itself.
None of them touches commit history; the snapshot_only baseline uses only these.
"""

from __future__ import annotations

import subprocess

from reconsider.data.diff_view import find_patch, split_diff
from reconsider.data.snapshot import Snapshot
from reconsider.tools.git_utils import run_git
from reconsider.tools.paging import page_text


def read_file(
    snapshot: Snapshot,
    path: str,
    start_line: int = 1,
) -> str:
    """
    Read a tracked repository file exactly as it existed at the cutoff.

    This never reads the current working-tree version. Long files are paged.
    """
    try:
        content = run_git(
            snapshot.repo_path,
            "show",
            f"{snapshot.cutoff_commit}:{path}",
        )
    except subprocess.CalledProcessError as exc:
        raise ValueError(
            f"File does not exist at snapshot cutoff: {path}"
        ) from exc
    return page_text(content, start_line)


def show_proposed_patch(
    snapshot: Snapshot,
    path: str,
    start_line: int = 1,
) -> str:
    """
    Show the proposed change's patch for one file (paged).

    This is the change under review, not repository history, so it is
    available to every method.
    """
    patch = find_patch(snapshot.proposed_diff, path)
    if patch is None:
        changed = [p.path for p in split_diff(snapshot.proposed_diff)]
        preview = ", ".join(changed[:20]) + (" ..." if len(changed) > 20 else "")
        raise ValueError(f"{path} is not changed by the proposed change. Changed files: {preview}")
    return page_text(patch.text, start_line)


# ===== Snapshot tools =====
# 下面两个工具只读cutoff时刻的文件树（git对象库里的版本），不读working tree，
# 也不涉及任何commit history；snapshot-only baseline只能用这类工具


def _pathspec(path: str | None) -> list[str]:
    """Turn an optional repository-relative path into git pathspec args."""
    if path is None:
        return []
    path = path.strip().lstrip("/")
    if not path or path == ".":
        return []
    return ["--", path]


def _limit_lines(lines: list[str], max_count: int, what: str) -> str:
    """Keep the first max_count lines and say so if anything was cut."""
    shown = lines[:max_count]
    text = "\n".join(shown)
    if len(lines) > max_count:
        text += (
            f"\n[Showing first {max_count} of {len(lines)} {what}. "
            "Increase max_count or narrow the path to see more.]"
        )
    return text


def list_files(
    snapshot: Snapshot,
    path: str | None = None,
    max_count: int = 20,        # 最多返回max_count个文件路径
) -> str:
    """
    List tracked files as they existed at the cutoff.

    If path is given, only files under that directory (or that exact file)
    are listed.
    """
    if max_count <= 0:
        raise ValueError("max_count must be greater than 0.")

    output = run_git(
        snapshot.repo_path,
        "ls-tree",
        "-r",
        "--name-only",
        snapshot.cutoff_commit,
        *_pathspec(path),
    )

    files = [line for line in output.splitlines() if line]
    if not files:
        return f"No files found at the snapshot cutoff under: {path or '.'}"

    return _limit_lines(files, max_count, "files")


def grep_snapshot(
    snapshot: Snapshot,
    term: str,
    path: str | None = None,
    max_count: int = 20,        # 最多返回max_count行匹配
) -> str:
    """
    Search file contents at the cutoff for a literal, case-insensitive term.

    Returns matching lines as "path:line_number:text".
    """
    if not term.strip():
        raise ValueError("Search term cannot be empty.")

    if max_count <= 0:
        raise ValueError("max_count must be greater than 0.")

    try:
        output = run_git(
            snapshot.repo_path,
            "grep",
            "-n",                   # 显示行号
            "-I",                   # 跳过二进制文件
            "-F",                   # term按字面匹配，不当作正则
            "-i",                   # 忽略大小写
            "-e",
            term,
            snapshot.cutoff_commit,     # 搜cutoff时的文件树，而不是working tree
            *_pathspec(path),
        )
    except subprocess.CalledProcessError as exc:
        # git grep没有匹配时返回1，这不是错误
        if exc.returncode == 1:
            return f"No matches for {term!r} at the snapshot cutoff."
        raise

    # 搜tree时每行以"<cutoff>:"开头，去掉它，只保留"path:line:text"
    prefix = f"{snapshot.cutoff_commit}:"
    matches = [
        line[len(prefix):] if line.startswith(prefix) else line
        for line in output.splitlines()
        if line
    ]

    return _limit_lines(matches, max_count, "matching lines")
