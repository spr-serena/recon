from __future__ import annotations

import subprocess
from pathlib import Path


# 统一的Git command executor，可以跑各种git命令，所以*args可以传入不同数量的str参数
# 考虑之后复用
def run_git(repo_path: Path, *args: str) -> str:
    """Run a git command inside repo_path and return stdout."""
    result = subprocess.run(
        ["git", "-C", str(repo_path), *args],      # -C让python自己去找目标repo；不用手动改变working directory的path
        capture_output=True,        # 返回本来会打印在cmd里的bytes
        text=True,                  # 把返回的bytes变成str
        encoding="utf-8",           # 解码时用UTF-8
        errors="replace",           # 若有无法解码的特殊字符，用特殊符号代替它
        check=True,
    )
    return result.stdout        # 返回capture_output=True返回的内容

def resolve_commit(repo_path: Path, ref: str) -> str:
    """
    Resolve a Git revision expression to a full commit SHA.

    Raises ValueError if ref does not resolve to a commit.
    """
    try:
        return run_git(
            repo_path,
            "rev-parse",
            "--verify",
            f"{ref}^{{commit}}",
        ).strip()
    except subprocess.CalledProcessError as exc:
        raise ValueError(
            f"Unknown or invalid commit reference: {ref}"
        ) from exc