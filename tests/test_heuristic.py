from __future__ import annotations

from pathlib import Path

import pytest

from reconsider.methods.heuristic import (
    adr_sections,
    decide,
    extract_adr_elements,
    extract_conflict_and_new,
    find_adoption_commit,
    normalize,
    parse_diff,
    strip_urls,
)


# ===== 纯文本部分 =====

def test_normalize_ignores_case_and_separators():
    assert normalize("LoadBalancer") == normalize("load-balancer") == normalize("load_balancer")


def test_strip_urls_keeps_link_text():
    text = "See [the Ingress docs](https://kubernetes.io/docs/ingress) and https://aws.amazon.com/elb now."
    stripped = strip_urls(text)
    assert "the Ingress docs" in stripped
    assert "kubernetes.io" not in stripped and "amazon.com" not in stripped


DIFF = """\
diff --git a/charts/values.yaml b/charts/values.yaml
--- a/charts/values.yaml
+++ b/charts/values.yaml
@@ -1,3 +1,3 @@
 global:
-  k8sIngress: {enabled: true}
+  k8sIngress: {enabled: false}
+  gatewayType: NodePort
diff --git a/yarn.lock b/yarn.lock
--- a/yarn.lock
+++ b/yarn.lock
@@ -1 +1 @@
-old-package@1.0
+someGeneratedName@2.0
"""


def test_parse_diff():
    d = parse_diff(DIFF)
    assert d["paths"] == ["charts/values.yaml", "yarn.lock"]
    assert "  k8sIngress: {enabled: true}" in d["removed"]
    assert ("charts/values.yaml", "  gatewayType: NodePort") in d["added"]
    # 上下文行（以空格开头）不算改动
    assert all("global:" not in line for line in d["removed"])


ADR = """\
# ADR005: Ingress

## Status

Accepted

## Context

We expose services with a `LoadBalancer` Service per app, which is costly.
In practice Kubernetes offers Ingress resources behind an ELB, see
[the docs](https://kubernetes.io/docs/concepts/services-networking/ingress/).

## Decision

We will run an ingress controller and use `k8sIngress` in charts/values.yaml.

## Consequences

Teams must learn about Prometheus.
"""


def test_adr_sections_keep_context_and_decision_only():
    text, used = adr_sections(ADR)
    assert used
    assert "LoadBalancer" in text and "ingress controller" in text
    assert "Prometheus" not in text and "Accepted" not in text


def test_adr_sections_fall_back_to_full_text():
    text, used = adr_sections("We use Yarn for packages.\nNothing else.")
    assert not used and "Yarn" in text


def test_extract_adr_elements():
    elements, _ = extract_adr_elements(ADR)
    norms = {normalize(e) for e in elements}
    for expected in ["loadbalancer", "k8singress", "chartsvaluesyaml", "elb", "ingress", "kubernetes"]:
        assert expected in norms, expected
    # 停用词、Consequences部分、网址都不应出现
    assert "service" not in norms and "prometheus" not in norms
    assert not any("kubernetesio" in n or "docs" in n for n in norms)


def test_conflict_and_new_elements():
    elements, _ = extract_adr_elements(ADR)
    groups = extract_conflict_and_new(ADR, elements, parse_diff(DIFF))
    conflict = {normalize(c) for c in groups["conflict"]}
    assert "k8singress" in conflict and "ingress" in conflict
    assert "elb" not in conflict     # 短词只做整词匹配，不会在别的词里误匹配
    new = {normalize(n) for n in groups["new_candidates"]}
    assert "gatewaytype" in new and "nodeport" in new
    assert "somegeneratedname" not in new   # 生成文件的+行被跳过


def test_new_elements_exclude_removed_and_adr_terms():
    diff = parse_diff(
        "diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n"
        "-movedHelper()\n+movedHelper()\n+brandNewThing()\n+k8sIngress\n"
    )
    groups = extract_conflict_and_new(ADR, extract_adr_elements(ADR)[0], diff)
    assert {normalize(n) for n in groups["new_candidates"]} == {"brandnewthing"}


# ===== 判定 =====

def _features(new_present_at_adoption: list[bool], overlap: float = 0.5) -> dict:
    """new_present_at_adoption: one bool per new element that exists at the cutoff."""
    return {
        "overlap": overlap,
        "new_elements": [
            {"term": f"n{i}", "present_at_adoption": p, "present_at_cutoff": True}
            for i, p in enumerate(new_present_at_adoption)
        ],
    }


@pytest.mark.parametrize(
    "present_at_adoption, expected_s2, expected",
    [
        ([False, False, False, False], 1.0, "RECONSIDER"),
        ([False, False, False, True], 0.75, "RECONSIDER"),
        ([False, True], 0.5, "UNCERTAIN"),
        ([True, True, True, False], 0.25, "ENFORCE"),
        ([True, True], 0.0, "ENFORCE"),
        ([], None, "UNCERTAIN"),
    ],
)
def test_decision_bands(present_at_adoption, expected_s2, expected):
    d = decide(_features(present_at_adoption), oracle=True, tau_low=0.3, tau_high=0.7)
    assert d["s2"] == expected_s2
    assert d["verdict"] == expected


def test_band_edges_are_inclusive():
    # S2 = 0.7 ≥ tau_high → RECONSIDER；S2 = 0.3 ≤ tau_low → ENFORCE
    seven = [False] * 7 + [True] * 3
    three = [False] * 3 + [True] * 7
    assert decide(_features(seven), oracle=True, tau_low=0.3, tau_high=0.7)["verdict"] == "RECONSIDER"
    assert decide(_features(three), oracle=True, tau_low=0.3, tau_high=0.7)["verdict"] == "ENFORCE"


def test_non_oracle_low_overlap_is_align_and_oracle_ignores_it():
    f = _features([True], overlap=0.05)
    assert decide(f, oracle=False, tau1=0.1)["verdict"] == "ALIGN"
    assert decide(f, oracle=True, tau1=0.1)["verdict"] == "ENFORCE"


# ===== 真实仓库（case 000；没有本地clone时跳过） =====

PROJECT_ROOT = Path(__file__).resolve().parents[1]
needs_gsp = pytest.mark.skipif(
    not (PROJECT_ROOT / "repos" / "gsp" / ".git").exists(), reason="repos/gsp not cloned",
)


@needs_gsp
def test_adoption_commit_follows_renames():
    from reconsider.tools.history_tools import is_reachable_from_cutoff
    from reconsider.data.snapshot import build_snapshot

    snapshot = build_snapshot(PROJECT_ROOT / "cases" / "000" / "case.json", PROJECT_ROOT / "repos")
    sha, how = find_adoption_commit(snapshot)
    assert not sha.startswith("f6df97e")    # 那是"rename adrs to adr"，不是ADR真正加入的commit
    assert "first commit adding" in how
    assert is_reachable_from_cutoff(snapshot, sha)


@needs_gsp
def test_features_only_use_elements_present_at_cutoff():
    from reconsider.methods.heuristic import compute_features
    from reconsider.data.snapshot import build_snapshot

    snapshot = build_snapshot(PROJECT_ROOT / "cases" / "000" / "case.json", PROJECT_ROOT / "repos")
    features = compute_features(snapshot)
    assert all(n["present_at_cutoff"] for n in features["new_elements"])
    assert not any("kubernetes.io" in e for e in features["adr_elements"])
