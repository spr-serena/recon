from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from reconsider.tools.history_tools import git_log, git_show, search_history
from reconsider.tools.snapshot_tools import grep_snapshot, list_files, read_file, show_proposed_patch
from reconsider.data.snapshot import Snapshot


# 一个工具 = 给模型看的JSON schema + 真正执行它的Python函数
# 所有LLM方法共用这一份注册表，避免同一个工具在不同方法里描述不一致
@dataclass(frozen=True)
class Tool:
    name: str
    schema: dict[str, Any]
    run: Callable[[Snapshot, dict[str, Any]], str]


TOOLS: dict[str, Tool] = {
    "read_file": Tool(
        name="read_file",
        schema={
            "type": "function",
            "name": "read_file",
            "description": (
                "Read a tracked repository file exactly as it existed at the "
                "historical cutoff. Long files are returned in pages."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Repository-relative path of the file.",
                    },
                    "start_line": {
                        "type": "integer",
                        "description": (
                            "Line to start from (1-based, default 1). Output is "
                            "limited to about 20,000 characters per call; the end "
                            "of the output says how to continue."
                        ),
                    },
                },
                "required": ["path"],
                "additionalProperties": False,      # 模型调用时，properties里的字段只能有这里定义的字段，不允许新参数出现在调用时的properties下
            },
        },
        run=lambda snapshot, args: read_file(
            snapshot,
            path=args["path"],
            start_line=args.get("start_line") or 1,
        ),
    ),
    "list_files": Tool(
        name="list_files",
        schema={
            "type": "function",
            "name": "list_files",
            "description": (
                "List tracked repository files as they existed at the "
                "historical cutoff. Optionally restrict the listing to a "
                "directory."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": ["string", "null"],
                        "description": (
                            "Optional repository-relative directory or file "
                            "path. Omit to list from the repository root."
                        ),
                    },
                    "max_count": {
                        "type": "integer",
                        "description": (
                            "Maximum number of file paths to return. "
                            "Use a modest number such as 10-30."
                        ),
                    },
                },
                "additionalProperties": False,
            },
        },
        run=lambda snapshot, args: list_files(
            snapshot,
            path=args.get("path"),
            max_count=args.get("max_count", 20),
        ),
    ),
    "grep_snapshot": Tool(
        name="grep_snapshot",
        schema={
            "type": "function",
            "name": "grep_snapshot",
            "description": (
                "Search the contents of repository files, as they existed at "
                "the historical cutoff, for a literal case-insensitive term. "
                "Returns matching lines as path:line_number:text."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "term": {
                        "type": "string",
                        "description": "Literal text to search for in file contents.",
                    },
                    "path": {
                        "type": ["string", "null"],
                        "description": (
                            "Optional repository-relative directory or file "
                            "path to restrict the search."
                        ),
                    },
                    "max_count": {
                        "type": "integer",
                        "description": (
                            "Maximum number of matching lines to return. "
                            "Use a modest number such as 10-30."
                        ),
                    },
                },
                "required": ["term"],
                "additionalProperties": False,
            },
        },
        run=lambda snapshot, args: grep_snapshot(
            snapshot,
            term=args["term"],
            path=args.get("path"),
            max_count=args.get("max_count", 20),
        ),
    ),
    "show_proposed_patch": Tool(
        name="show_proposed_patch",
        schema={
            "type": "function",
            "name": "show_proposed_patch",
            "description": (
                "Show the patch of one file in the proposed change. Use it for "
                "files listed under CHANGED FILES whose patch was not shown. "
                "Long patches are returned in pages."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path of a changed file, as listed under CHANGED FILES.",
                    },
                    "start_line": {
                        "type": "integer",
                        "description": (
                            "Line to start from (1-based, default 1). Output is "
                            "limited to about 20,000 characters per call; the end "
                            "of the output says how to continue."
                        ),
                    },
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
        run=lambda snapshot, args: show_proposed_patch(
            snapshot,
            path=args["path"],
            start_line=args.get("start_line") or 1,
        ),
    ),
    "git_show": Tool(
        name="git_show",
        schema={
            "type": "function",
            "name": "git_show",
            "description": (
                "Inspect the commit message, changed-file summary, and diff of "
                "one historical commit. The commit must be visible from the "
                "snapshot cutoff. Long output is returned in pages; the commit "
                "message is always on the first page."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "commit": {
                        "type": "string",
                        "description": "A full or abbreviated Git commit SHA.",
                    },
                    "path": {
                        "type": ["string", "null"],
                        "description": (
                            "Optional repository-relative path: show only this "
                            "file's part of the commit's diff."
                        ),
                    },
                    "start_line": {
                        "type": "integer",
                        "description": (
                            "Line to start from (1-based, default 1). Output is "
                            "limited to about 20,000 characters per call; the end "
                            "of the output says how to continue."
                        ),
                    },
                },
                "required": ["commit"],
                "additionalProperties": False,
            },
        },
        run=lambda snapshot, args: git_show(
            snapshot,
            commit=args["commit"],
            path=args.get("path"),
            start_line=args.get("start_line") or 1,
        ),
    ),
    "git_log": Tool(
        name="git_log",
        schema={
            "type": "function",
            "name": "git_log",
            "description": (
                "Browse commits reachable from the historical cutoff. "
                "Optionally search commit messages for a keyword."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "max_count": {
                        "type": "integer",
                        "description": (
                            "Maximum number of matching commits to return. "
                            "Use a modest number such as 10-30."
                        ),
                    },
                    "grep": {
                        "type": ["string", "null"],
                        "description": (
                            "Optional case-insensitive keyword to search for "
                            "in commit messages."
                        ),
                    },
                },
                "additionalProperties": False,
            },
        },
        run=lambda snapshot, args: git_log(
            snapshot,
            max_count=args.get("max_count", 20),
            grep=args.get("grep"),
        ),
    ),
    "search_history": Tool(
        name="search_history",
        schema={
            "type": "function",
            "name": "search_history",
            "description": (
                "Search historical commit diffs for a literal text term. "
                "Useful for discovering when a component, configuration key, "
                "technology, or architectural concept changed."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "term": {
                        "type": "string",
                        "description": "Literal text to search for in historical diffs.",
                    },
                    "max_count": {
                        "type": "integer",
                        "description": (
                            "Maximum number of matching commits to return. "
                            "Use a modest number such as 10-30."
                        ),
                    },
                },
                "required": ["term"],
                "additionalProperties": False,
            },
        },
        run=lambda snapshot, args: search_history(
            snapshot,
            term=args["term"],
            max_count=args.get("max_count", 20),
        ),
    ),
}


# 所有LLM方法默认使用的工具集
ALL_TOOL_NAMES: tuple[str, ...] = tuple(TOOLS)

# 只读cutoff时刻文件树的工具，不涉及commit history；snapshot-only baseline使用
SNAPSHOT_TOOL_NAMES: tuple[str, ...] = (
    "read_file",
    "list_files",
    "grep_snapshot",
    "show_proposed_patch",      # 查看的是提议的改动本身，不涉及history
)


def get_tools(names: tuple[str, ...] | list[str]) -> list[Tool]:
    """Look up tools by name, failing loudly on typos."""
    unknown = [name for name in names if name not in TOOLS]
    if unknown:
        raise ValueError(f"Unknown tool(s): {unknown}")
    return [TOOLS[name] for name in names]
