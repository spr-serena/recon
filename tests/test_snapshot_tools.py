"""
Leakage checks for the snapshot tools, run against the local clone used by case 000 (formerly P076).

Case 000's cutoff is the parent of the change commit. ADR025-ingress.md (the
successor ADR) exists in the current repository but not at the cutoff, so
the snapshot tools must not be able to see it.

Skipped when repos/gsp has not been cloned.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from reconsider.tools.snapshot_tools import grep_snapshot, list_files, read_file
from reconsider.tools.git_utils import run_git
from reconsider.data.snapshot import build_snapshot


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CASE_PATH = PROJECT_ROOT / "cases" / "000" / "case.json"
REPOS_DIR = PROJECT_ROOT / "repos"
FUTURE_ADR = "docs/architecture/adr/ADR025-ingress.md"

pytestmark = pytest.mark.skipif(
    not (REPOS_DIR / "gsp" / ".git").exists(),
    reason="local clone repos/gsp not available",
)


@pytest.fixture(scope="module")
def snapshot():
    return build_snapshot(CASE_PATH, REPOS_DIR)


def test_future_adr_exists_in_current_repo(snapshot):
    # 先确认这个测试有意义：未来的ADR在最新版本里确实存在
    head_files = run_git(snapshot.repo_path, "ls-tree", "-r", "--name-only", "HEAD")
    assert FUTURE_ADR in head_files.splitlines()


def test_list_files_does_not_see_future_adr(snapshot):
    listing = list_files(snapshot, path="docs/architecture/adr", max_count=1000)
    assert "ADR005-ingress.md" in listing
    assert "ADR025" not in listing


def test_grep_snapshot_does_not_see_future_content(snapshot):
    assert grep_snapshot(snapshot, "ADR025").startswith("No matches")


def test_read_file_cannot_read_future_adr(snapshot):
    with pytest.raises(ValueError, match="does not exist at snapshot cutoff"):
        read_file(snapshot, FUTURE_ADR)


def test_grep_snapshot_returns_path_line_text(snapshot):
    result = grep_snapshot(
        snapshot, "k8sIngress", path="charts/gsp-istio", max_count=5,
    )
    first = result.splitlines()[0]
    path, line_no, _ = first.split(":", 2)
    assert path.startswith("charts/gsp-istio/")
    assert line_no.isdigit()
    assert snapshot.cutoff_commit not in result


def test_list_files_truncation_note(snapshot):
    result = list_files(snapshot, max_count=3)
    lines = result.splitlines()
    assert len(lines) == 4
    assert lines[-1].startswith("[Showing first 3 of ")


def test_invalid_arguments(snapshot):
    with pytest.raises(ValueError):
        grep_snapshot(snapshot, "   ")
    with pytest.raises(ValueError):
        list_files(snapshot, max_count=0)
