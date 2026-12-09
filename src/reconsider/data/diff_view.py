"""
How the proposed change is shown to the LLM methods.

The full diff stays in Snapshot.proposed_diff (the heuristics use it). The LLM
methods see a rendered view:

- a complete list of changed files (status and +/- line counts), always;
- the patch of each file, except:
    * generated files (lock files, minified assets): never shown,
    * a file whose patch is longer than PATCH_FILE_LIMIT (N): not shown,
    * if the rendered text (file list + notes + patches) still exceeds
      PATCH_BUDGET (M), more files are left out in this order: deleted files (their old content can be read
      with read_file), then test files, then other files, largest first.
- every file that is not shown gets a one-line note saying why and how to see
  it (show_proposed_patch, or read_file for deleted files).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import PurePosixPath


PATCH_FILE_LIMIT = 20_000   # N：单个文件的补丁超过它就不放进case input
PATCH_BUDGET = 60_000       # M：case input里diff部分的总上限（文件清单、省略说明、补丁全部算在内）

GENERATED_FILE_NAMES = {
    "yarn.lock", "package-lock.json", "npm-shrinkwrap.json", "pnpm-lock.yaml",
    "go.sum", "gemfile.lock", "poetry.lock", "pipfile.lock", "cargo.lock",
    "composer.lock", "mix.lock",
}
GENERATED_SUFFIXES = (".min.js", ".min.css", ".map")

_TEST_DIRS = {"test", "tests", "spec", "specs", "__tests__", "fixtures", "__fixtures__", "testdata"}
_TEST_NAME = re.compile(r"(^test_|_test\.|\.test\.|\.spec\.|Test\.|Tests\.|_spec\.)")


@dataclass
class FilePatch:
    path: str
    status: str         # added / removed / modified / renamed
    added: int          # 新增行数
    removed: int        # 删除行数
    text: str           # 这个文件完整的补丁（从 "diff --git" 开始）


def is_generated_file(path: str) -> bool:
    name = PurePosixPath(path).name.lower()
    return name in GENERATED_FILE_NAMES or name.endswith(GENERATED_SUFFIXES)


def is_test_file(path: str) -> bool:
    p = PurePosixPath(path)
    return any(part.lower() in _TEST_DIRS for part in p.parts[:-1]) or bool(_TEST_NAME.search(p.name))


def split_diff(diff_text: str) -> list[FilePatch]:
    """Split a unified diff (git diff output) into one FilePatch per file."""
    chunks = re.split(r"(?m)^(?=diff --git )", diff_text)
    patches = []
    for chunk in chunks:
        header = re.match(r"diff --git a/(.+?) b/(.+)\n", chunk)
        if not header:
            continue
        old_path, path = header.group(1), header.group(2)

        if re.search(r"(?m)^new file mode", chunk):
            status = "added"
        elif re.search(r"(?m)^deleted file mode", chunk):
            status = "removed"
        elif re.search(r"(?m)^rename from", chunk) or old_path != path:
            status = "renamed"
        else:
            status = "modified"

        added = removed = 0
        for line in chunk.splitlines():
            if line.startswith("+") and not line.startswith("+++"):
                added += 1
            elif line.startswith("-") and not line.startswith("---"):
                removed += 1

        patches.append(FilePatch(path=path, status=status, added=added, removed=removed, text=chunk))
    return patches


def find_patch(diff_text: str, path: str) -> FilePatch | None:
    path = path.strip().lstrip("/")
    for patch in split_diff(diff_text):
        if patch.path == path:
            return patch
    return None


def _omission_priority(patch: FilePatch) -> int:
    # 预算不够时先省略的排在前面：删除的文件 → 测试 → 其他
    if patch.status == "removed":
        return 0
    if is_test_file(patch.path):
        return 1
    return 2


def render_proposed_diff(
    diff_text: str,
    file_limit: int = PATCH_FILE_LIMIT,
    budget: int = PATCH_BUDGET,
) -> tuple[str, dict]:
    """
    Return (rendered text, info). info lists which files were left out and why.

    budget (M) covers the whole rendered text: file list, notes and patches.
    """
    patches = split_diff(diff_text)
    omitted: dict[str, str] = {}

    for patch in patches:
        if is_generated_file(patch.path):
            omitted[patch.path] = "generated file"
        elif len(patch.text) > file_limit:
            omitted[patch.path] = f"patch over {file_limit:,} characters"

    # 超出预算时按优先级逐个省略，每次都按实际渲染出的长度（含清单和说明）重新计算
    text = _assemble(patches, omitted)
    candidates = sorted(
        (p for p in patches if p.path not in omitted),
        key=lambda p: (_omission_priority(p), -len(p.text)),
    )
    for patch in candidates:
        if len(text) <= budget:
            break
        omitted[patch.path] = "over the total size budget"
        text = _assemble(patches, omitted)

    info = {
        "files": len(patches),
        "raw_chars": len(diff_text),
        "shown_patch_chars": sum(len(p.text) for p in patches if p.path not in omitted),
        "rendered_chars": len(text),
        "omitted": omitted,
    }
    return text, info


def _assemble(patches: list[FilePatch], omitted: dict[str, str]) -> str:
    lines = [f"CHANGED FILES ({len(patches)}):"]
    for p in patches:
        lines.append(f"  {p.status:<9}{p.path}  +{p.added}/-{p.removed}")

    lines.append("")
    lines.append("PATCHES:")
    if omitted:
        # 说明只写一次，避免每个被省略的文件都重复一长串提示
        lines.append(
            f'({len(omitted)} patch(es) below are marked "not shown". View any of them with '
            "show_proposed_patch(path). A removed file's old content can also be read "
            "with read_file.)"
        )
    for p in patches:
        if p.path not in omitted:
            lines.append(p.text.rstrip("\n"))
            continue
        lines.append(f"--- {p.path} ({p.status}, +{p.added}/-{p.removed}): not shown [{omitted[p.path]}]")

    return "\n".join(lines) + "\n"
