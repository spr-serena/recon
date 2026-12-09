"""
Paged tools and the rendered diff on real repositories (skipped without clones).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from reconsider.data.diff_view import render_proposed_diff
from reconsider.tools.history_tools import git_show
from reconsider.tools.snapshot_tools import read_file, show_proposed_patch
from reconsider.data.snapshot import build_snapshot


ROOT = Path(__file__).resolve().parents[1]


def _snapshot(case_id: str, repo: str):
    if not (ROOT / "repos" / repo / ".git").exists():
        pytest.skip(f"repos/{repo} not cloned")
    return build_snapshot(ROOT / "cases" / case_id / "case.json", ROOT / "repos")


def test_git_show_pages_a_huge_commit_and_keeps_message_first():
    s = _snapshot("000", "gsp")
    page = git_show(s, "60181fc7")
    assert page.startswith("commit 60181fc7")
    assert "Create istio ingress for the canary" in page
    assert len(page) < 21_000 and "call again with start_line=" in page


def test_git_show_path_filter():
    s = _snapshot("000", "gsp")
    full = git_show(s, "532f56e9")
    one = git_show(s, "532f56e9", path="modules/gsp-cluster/alb.tf")
    assert "alb.tf" in one and len(one) <= len(full)


def test_git_show_still_blocks_future_commits():
    s = _snapshot("000", "gsp")
    with pytest.raises(ValueError, match="outside the snapshot boundary"):
        git_show(s, "fb81d93", path="docs")


def test_show_proposed_patch_and_unknown_path():
    s = _snapshot("000", "gsp")
    patch = show_proposed_patch(s, "charts/gsp-istio/values.yaml")
    assert patch.startswith("diff --git a/charts/gsp-istio/values.yaml")
    with pytest.raises(ValueError, match="not changed by the proposed change"):
        show_proposed_patch(s, "README.md")


def test_deleted_file_is_omitted_but_readable_at_cutoff():
    s = _snapshot("005", "meadow")
    text, info = render_proposed_diff(s.proposed_diff)
    assert info["rendered_chars"] <= 60_000
    assert "app/lib/meadow/accounts/ldap.ex" in info["omitted"]
    assert "app/lib/meadow/accounts/ldap.ex (removed" in text
    content = read_file(s, "app/lib/meadow/accounts/ldap.ex")
    assert "defmodule" in content


def test_huge_minified_bundle_is_omitted_and_pageable():
    s = _snapshot("002", "register-a-food-business-front-end")
    text, info = render_proposed_diff(s.proposed_diff)
    assert "yarn.lock" in info["omitted"] and info["omitted"]["yarn.lock"] == "generated file"
    assert "src/server/static/auto-complete/bundle.js" in info["omitted"]
    assert info["rendered_chars"] < 70_000
    page = show_proposed_patch(s, "src/server/static/auto-complete/bundle.js")
    assert len(page) < 21_000 and "start_line=" in page
