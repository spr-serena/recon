from __future__ import annotations


# ===== 内容型工具的统一翻页 =====
# read_file / git_show / show_proposed_patch 每次最多返回这么多字符；
# 超出时注明看到了哪几行、一共多少行，模型可以用 start_line 接着往下看
CONTENT_PAGE_CHARS = 20_000


def page_text(
    text: str,
    start_line: int = 1,
    max_chars: int = CONTENT_PAGE_CHARS,
) -> str:
    """
    Return the lines of text starting at start_line (1-based), up to max_chars.

    A note at the end says which lines were shown and how to continue. A
    single line longer than max_chars (e.g. minified code) is cut.
    """
    lines = text.splitlines(keepends=True)
    total = len(lines)

    if start_line < 1:
        raise ValueError("start_line must be at least 1.")
    if total == 0:
        return text
    if start_line > total:
        raise ValueError(f"start_line {start_line} is past the end ({total} lines).")

    out: list[str] = []
    used = 0
    end = start_line - 1
    for index in range(start_line - 1, total):
        line = lines[index]
        if used + len(line) > max_chars:
            if not out:
                # 第一行就超长：截断这一行
                out.append(line[:max_chars] + "\n[line cut: it is longer than the page]\n")
                end = index + 1
            break
        out.append(line)
        used += len(line)
        end = index + 1

    page = "".join(out)
    if start_line == 1 and end == total:
        return page

    note = f"[showing lines {start_line}-{end} of {total}"
    if end < total:
        note += f"; call again with start_line={end + 1} to continue"
    return page.rstrip("\n") + "\n" + note + "]"
