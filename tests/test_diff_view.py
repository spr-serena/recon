from __future__ import annotations

import pytest

from reconsider.data.diff_view import (
    find_patch,
    is_generated_file,
    is_test_file,
    render_proposed_diff,
    split_diff,
)
from reconsider.tools.paging import page_text


def _patch(path: str, body_lines: int, status: str = "modified", line: str = "x" * 50) -> str:
    header = f"diff --git a/{path} b/{path}\n"
    if status == "added":
        header += "new file mode 100644\n--- /dev/null\n"
    elif status == "removed":
        header += "deleted file mode 100644\n"
        header += f"--- a/{path}\n+++ /dev/null\n"
    if status != "removed":
        header += f"--- a/{path}\n+++ b/{path}\n" if status == "modified" else f"+++ b/{path}\n"
    sign = "-" if status == "removed" else "+"
    return header + "@@ -1 +1 @@\n" + "".join(f"{sign}{line}\n" for _ in range(body_lines))


def test_split_diff_status_and_counts():
    diff = _patch("a.py", 3) + _patch("b.py", 2, "added") + _patch("c.py", 4, "removed")
    patches = {p.path: p for p in split_diff(diff)}
    assert patches["a.py"].status == "modified" and patches["a.py"].added == 3
    assert patches["b.py"].status == "added"
    assert patches["c.py"].status == "removed" and patches["c.py"].removed == 4
    assert find_patch(diff, "/c.py").path == "c.py"


def test_file_classification():
    assert is_generated_file("web/yarn.lock") and is_generated_file("static/app.min.js")
    assert not is_generated_file("src/bundle.js")      # 不按名字猜打包产物，交给大小上限处理
    assert is_test_file("src/test/java/FooTest.java")
    assert is_test_file("app/__tests__/x.js") and is_test_file("lib/foo.spec.ts")
    assert not is_test_file("src/main/java/Foo.java")


def test_render_keeps_full_file_list_and_marks_omissions():
    diff = _patch("src/app.py", 2) + _patch("yarn.lock", 5)
    text, info = render_proposed_diff(diff)
    assert "CHANGED FILES (2):" in text
    assert "yarn.lock" in text.split("PATCHES:")[0]       # 清单里有
    assert "--- yarn.lock (modified, +5/-0): not shown [generated file]" in text
    assert "View any of them with show_proposed_patch(path)" in text
    assert info["omitted"] == {"yarn.lock": "generated file"}
    assert "+" + "x" * 50 in text                          # app.py 的补丁完整保留


def test_single_file_limit():
    diff = _patch("big.py", 100) + _patch("small.py", 1)
    _, info = render_proposed_diff(diff, file_limit=1000, budget=10_000)
    assert "big.py" in info["omitted"] and "small.py" not in info["omitted"]


def test_budget_drops_deleted_then_tests_then_largest():
    diff = (
        _patch("src/core.py", 10)                       # 其他文件（小）
        + _patch("src/big.py", 30)                      # 其他文件（大）
        + _patch("tests/test_core.py", 20)              # 测试
        + _patch("src/old.py", 20, status="removed")    # 被删除的文件
    )
    full, _ = render_proposed_diff(diff, file_limit=10**9, budget=10**9)

    # 预算从"刚好放得下"开始逐步收紧，记录文件被省略的先后顺序
    order = []
    for budget in range(len(full), 0, -50):
        _, info = render_proposed_diff(diff, file_limit=10**9, budget=budget)
        order += [p for p in info["omitted"] if p not in order]
    assert order == ["src/old.py", "tests/test_core.py", "src/big.py", "src/core.py"]


def test_budget_covers_file_list_and_notes():
    diff = "".join(_patch(f"src/f{i}.py", 5) for i in range(40))
    text, info = render_proposed_diff(diff, file_limit=10**9, budget=8_000)
    assert len(text) <= 8_000 and info["rendered_chars"] == len(text)
    assert "CHANGED FILES (40):" in text      # 清单完整保留
    assert 0 < len(info["omitted"]) < 40     # 省略了一部分，仍有补丁展示


def test_instruction_appears_once_and_mentions_read_file():
    diff = _patch("src/old.py", 20, status="removed") + _patch("src/a.py", 20) + _patch("src/b.py", 20)
    text, _ = render_proposed_diff(diff, file_limit=10, budget=10)
    assert text.count("show_proposed_patch(path)") == 1
    assert "removed file's old content can also be read with read_file" in text
    assert "--- src/old.py (removed, +0/-20): not shown" in text


def test_no_instruction_when_nothing_is_omitted():
    text, _ = render_proposed_diff(_patch("src/a.py", 2))
    assert "show_proposed_patch" not in text


# ===== 翻页 =====

def test_page_text_short_text_unchanged():
    assert page_text("a\nb\n") == "a\nb\n"


def test_page_text_pages_and_continues():
    text = "".join(f"line {i}\n" for i in range(1, 101))
    first = page_text(text, max_chars=100)
    assert first.startswith("line 1\n")
    assert "call again with start_line=" in first
    next_start = int(first.rsplit("start_line=", 1)[1].split()[0])
    second = page_text(text, start_line=next_start, max_chars=100)
    assert second.startswith(f"line {next_start}\n")

    last = page_text(text, start_line=100, max_chars=100)
    assert "[showing lines 100-100 of 100]" in last


def test_page_text_cuts_a_single_huge_line():
    out = page_text("y" * 1000 + "\nshort\n", max_chars=100)
    assert out.startswith("y" * 100) and "[line cut" in out
    assert "start_line=2" in out


def test_page_text_bad_start_line():
    with pytest.raises(ValueError):
        page_text("a\n", start_line=5)
    with pytest.raises(ValueError):
        page_text("a\n", start_line=0)
