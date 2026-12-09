"""
Heuristic baseline: no LLM, only lexical matching and presence checks in git.

Pipeline (each step has a source in prior work):

1. Extract the elements the ADR refers to (backticks, paths, identifiers,
   technology names; URLs removed first), as in Tan et al. (EMSE 2023) for
   code-element references in documentation.
2. Conflict check (non-oracle version only): lexical overlap between ADR
   elements and the changed lines/paths of the diff, as in the lexical
   baseline of Premise Recovery (arXiv 2611.21367). Low overlap -> ALIGN.
3. One presence signal, using Tan et al.'s "present at one revision, absent at
   another" check at two points in time (ADR adoption and cutoff):
     S2: among the elements the change newly uses that already exist in the
         repository at the cutoff, the share that did NOT exist when the ADR
         was adopted.
   Elements the change creates itself (absent at the cutoff) say nothing about
   what happened before the change, so they are left out.
4. Two thresholds on S2: low -> ENFORCE, middle -> UNCERTAIN, high -> RECONSIDER.

(An earlier draft also had S1 = "conflict elements gone by the cutoff". It is
always 0 here: the diff starts from the cutoff, so anything it removes still
exists at the cutoff. It was dropped.)

Features (steps 1-3) are computed once and stored in the trace; decide() only
applies thresholds, so the sensitivity sweep can re-decide without git.
"""

from __future__ import annotations

import json
import re
import subprocess
from collections import Counter
from pathlib import Path

from reconsider.data.diff_view import is_generated_file
from reconsider.tools.git_utils import run_git
from reconsider.llm.loop import AgentRunResult
from reconsider.data.snapshot import Snapshot


# ===== 事先固定的参数（写进代码后不再调整；敏感性分析会扫描它们） =====

DEFAULT_TAU1 = 0.1      # 重合度低于它 → ALIGN（只用于非oracle版本）
DEFAULT_TAU_LOW = 0.3   # S2 ≤ 它 → ENFORCE
DEFAULT_TAU_HIGH = 0.7  # S2 ≥ 它 → RECONSIDER；两者之间 → UNCERTAIN

MAX_NEW_ELEMENTS = 20       # 最多用多少个"cutoff时已存在"的新元素计算S2
MAX_NEW_CANDIDATES = 60     # 为了凑够上面的数量，最多检查多少个候选
SHORT_TERM = 4              # 归一化后短于它的元素只做整词匹配

# 生成文件（lock文件、压缩资源）：抽取新元素时跳过它们的+行（类比Tan et al.排除fenced code block）
# 判断规则与LLM方法看到的diff共用：见 reconsider.data.diff_view.is_generated_file

STOPWORDS = {
    # 英语常用词
    "the", "and", "for", "with", "that", "this", "from", "have", "will", "into",
    "when", "which", "their", "there", "these", "those", "would", "should",
    "could", "about", "other", "using", "used", "also", "than", "then", "they",
    "them", "such", "each", "only", "more", "most", "some", "what", "where",
    "while", "being", "been", "does", "make", "need", "needs", "like", "however",
    "because", "within", "without", "between", "both", "through", "over",
    # ADR模板词
    "adr", "status", "accepted", "proposed", "superseded", "deprecated",
    "decision", "decisions", "context", "consequences", "consequence",
    "option", "options", "considered", "date", "author", "authors",
    # 到处都是的代码/配置词
    "true", "false", "null", "none", "nil", "undefined", "config",
    "configuration", "default", "defaults", "value", "values", "name", "names",
    "service", "services", "type", "types", "string", "number", "object", "list",
    "data", "file", "files", "test", "tests", "spec", "docs", "doc", "src", "lib",
    "app", "main", "index", "http", "https", "www", "github", "com", "readme",
    "todo", "version", "id", "key", "keys", "path", "paths", "error", "errors",
    "return", "function", "const", "import", "export", "public", "private",
    "class", "self", "new", "get", "set", "use",
}

_HEADING = re.compile(r"^(#{1,6})\s*(.+?)\s*$")
_MD_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")         # [text](url) → text
_URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_BACKTICK = re.compile(r"`([^`\n]{2,80})`")
_PATH = re.compile(r"(?<![\w/])(?:[\w.-]+/)+[\w.-]+")
_FILENAME = re.compile(
    r"\b[\w-]+\.(?:md|ya?ml|json|jsx?|tsx?|py|rb|exs?|go|java|scala|kt|tf|lock|"
    r"toml|xml|gradle|sh|sql|css|scss|html|cfg|ini|properties)\b",
    re.IGNORECASE,
)
_CAMEL = re.compile(r"\b[a-z][a-z0-9]*[A-Z][A-Za-z0-9]*\b")        # k8sIngress
_PASCAL = re.compile(r"\b[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*\b")        # LoadBalancer
_DOTTED = re.compile(r"\b[A-Za-z_][\w-]*(?:\.[A-Za-z_][\w-]*)+\b")   # k8sIngress.enabled
_JOINED = re.compile(r"\b[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)+\b")       # nginx-ingress
_ACRONYM = re.compile(r"\b[A-Z][A-Z0-9]{1,5}\b")                      # ELB, AWS
_WORD = re.compile(r"[A-Za-z][A-Za-z0-9]*")


# ===== 第1层：纯文本抽取 =====

def normalize(term: str) -> str:
    """Lowercase and drop separators, so LoadBalancer == load-balancer."""
    return re.sub(r"[\s\-_./]", "", term.lower())


def strip_urls(text: str) -> str:
    """Keep link text, drop link targets and bare URLs (they are not code elements)."""
    return _URL.sub(" ", _MD_LINK.sub(r"\1", text))


def parse_diff(diff_text: str) -> dict:
    """
    Split a unified diff into removed lines, added lines (with their file),
    and changed paths. Context lines (starting with a space) are ignored.
    """
    removed: list[str] = []
    added: list[tuple[str, str]] = []
    paths: list[str] = []
    current = ""

    for line in diff_text.splitlines():
        if line.startswith("diff --git "):
            match = re.match(r"diff --git a/(.+?) b/(.+)$", line)
            current = match.group(2) if match else ""
            if current:
                paths.append(current)
        elif line.startswith(("+++", "---")):
            continue
        elif line.startswith("+"):
            added.append((current, line[1:]))
        elif line.startswith("-"):
            removed.append(line[1:])

    return {"removed": removed, "added": added, "paths": paths}


def adr_sections(adr_text: str) -> tuple[str, bool]:
    """
    Return the Context and Decision sections of the ADR (and True), or the
    full text (and False) when no such headings exist.
    """
    picked: list[str] = []
    keep_level: int | None = None

    for line in adr_text.splitlines():
        match = _HEADING.match(line)
        if match:
            level, title = len(match.group(1)), match.group(2).lower()
            if keep_level is not None and level <= keep_level:
                keep_level = None
            # 一级标题是文档标题（如"# ADR001: Decision on X"），不算章节
            if keep_level is None and level > 1 and ("decision" in title or "context" in title):
                keep_level = level
                continue
        if keep_level is not None:
            picked.append(line)

    if picked:
        return "\n".join(picked), True
    return adr_text, False


def _prose_terms(text: str) -> list[str]:
    """Capitalised words that are not the first word of a sentence (technology names)."""
    terms = []
    for sentence in re.split(r"(?<=[.!?:])\s+|\n+", text):
        words = _WORD.findall(sentence)
        for word in words[1:]:
            if word[0].isupper() and word[1:].islower() and len(word) >= 4:
                terms.append(word)
    return terms


def _code_terms(text: str) -> list[str]:
    terms = []
    for pattern in (_BACKTICK, _PATH, _FILENAME, _CAMEL, _PASCAL, _DOTTED, _JOINED):
        terms.extend(m.group(1) if pattern is _BACKTICK else m.group(0) for m in pattern.finditer(text))
    return terms


def _keep(term: str) -> bool:
    norm = normalize(term)
    if len(norm) < 2 or norm in STOPWORDS or norm.isdigit():
        return False
    return term.strip().lower() not in STOPWORDS


def _rank(terms: list[str]) -> list[str]:
    """Deduplicate by normalized form (first spelling wins), most frequent first."""
    counts = Counter(normalize(t) for t in terms)
    first: dict[str, str] = {}
    for t in terms:
        first.setdefault(normalize(t), t.strip())
    return [first[n] for n, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]


def extract_adr_elements(adr_text: str) -> tuple[list[str], bool]:
    """
    Elements the ADR refers to, from its Context/Decision sections.

    Returns (elements, used_sections). If fewer than 3 elements are found, the
    ADR's content words (length >= 5, not stopwords) are added as a fallback.
    """
    text, used_sections = adr_sections(adr_text)
    text = strip_urls(text)
    terms = [t for t in _code_terms(text) + _ACRONYM.findall(text) + _prose_terms(text) if _keep(t)]
    elements = _rank(terms)

    if len(elements) < 3:
        words = [w for w in _WORD.findall(text) if len(w) >= 5 and _keep(w)]
        elements = _rank(terms + words)

    return elements, used_sections


def _matches(term: str, haystack_lines: list[str], normalized_lines: list[str]) -> bool:
    norm = normalize(term)
    if len(norm) >= SHORT_TERM:
        return any(norm in line for line in normalized_lines)
    word = re.compile(r"(?<![A-Za-z0-9])" + re.escape(term) + r"(?![A-Za-z0-9])", re.IGNORECASE)
    return any(word.search(line) for line in haystack_lines)


def extract_conflict_and_new(adr_text: str, adr_elements: list[str], diff: dict) -> dict:
    """
    Conflict elements: ADR elements appearing in changed lines or paths.
    New-element candidates: identifiers in added lines (generated files
    skipped) that are not in the ADR and not in removed lines, most frequent first.
    """
    removed = diff["removed"]
    added_all = [text for _, text in diff["added"]]
    corpus = removed + added_all + diff["paths"]
    corpus_norm = [normalize(line) for line in corpus]

    conflict = [e for e in adr_elements if _matches(e, corpus, corpus_norm)]

    adr_norm = normalize(adr_text)
    removed_norm = [normalize(line) for line in removed]
    added_code = [text for path, text in diff["added"] if not is_generated_file(path)]
    candidates = [t for t in _code_terms("\n".join(added_code)) if _keep(t) and len(normalize(t)) >= SHORT_TERM]
    new = [
        t for t in _rank(candidates)
        if normalize(t) not in adr_norm
        and not any(normalize(t) in line for line in removed_norm)
    ]

    return {"conflict": conflict, "new_candidates": new}


# ===== 第2层：git中的存在性检查（只看ADR加入时和cutoff两个时间点） =====

def find_adoption_commit(snapshot: Snapshot) -> tuple[str, str]:
    """
    The commit that first added the ADR (following renames), reachable from
    the cutoff. Returns (sha, how_found).
    """
    added = run_git(
        snapshot.repo_path, "log", "--follow", "--diff-filter=A", "--format=%H",
        snapshot.cutoff_commit, "--", snapshot.adr_path,
    ).split()
    if added:
        return added[-1], "first commit adding the file (--follow)"

    touched = run_git(
        snapshot.repo_path, "log", "--follow", "--format=%H",
        snapshot.cutoff_commit, "--", snapshot.adr_path,
    ).split()
    if touched:
        return touched[-1], "fallback: earliest commit touching the file"
    raise ValueError(f"ADR {snapshot.adr_path} has no history before the cutoff")


class _Presence:
    """Is a term present (in file paths or file contents) at a given commit?"""

    def __init__(self, repo_path: Path):
        self.repo_path = repo_path
        self._paths: dict[str, list[str]] = {}

    def _tree_paths(self, commit: str) -> list[str]:
        if commit not in self._paths:
            names = run_git(self.repo_path, "ls-tree", "-r", "--name-only", commit)
            self._paths[commit] = [normalize(p) for p in names.splitlines()]
        return self._paths[commit]

    def __call__(self, term: str, commit: str) -> bool:
        norm = normalize(term)
        if len(norm) >= SHORT_TERM and any(norm in p for p in self._tree_paths(commit)):
            return True
        result = subprocess.run(
            ["git", "-C", str(self.repo_path), "grep", "-q", "-I", "-F", "-i", "-e", term, commit],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        if result.returncode in (0, 1):
            return result.returncode == 0
        raise RuntimeError(f"git grep failed for {term!r}: {result.stderr.strip()}")


def compute_features(snapshot: Snapshot) -> dict:
    """Everything decide() needs, computed without any thresholds."""
    adr_elements, used_sections = extract_adr_elements(snapshot.adr_text)
    diff = parse_diff(snapshot.proposed_diff)
    groups = extract_conflict_and_new(snapshot.adr_text, adr_elements, diff)

    adoption, how = find_adoption_commit(snapshot)
    present = _Presence(snapshot.repo_path)

    # 按出现次数从高到低检查候选，直到凑够 MAX_NEW_ELEMENTS 个"cutoff时已存在"的新元素
    new_elements = []
    created_by_change = []
    for term in groups["new_candidates"][:MAX_NEW_CANDIDATES]:
        if len(new_elements) >= MAX_NEW_ELEMENTS:
            break
        if present(term, snapshot.cutoff_commit):
            new_elements.append({
                "term": term,
                "present_at_adoption": present(term, adoption),
                "present_at_cutoff": True,
            })
        else:
            created_by_change.append(term)

    return {
        "adoption_commit": adoption,
        "adoption_found_by": how,
        "cutoff_commit": snapshot.cutoff_commit,
        "used_adr_sections": used_sections,
        "adr_elements": adr_elements,
        "conflict_elements": groups["conflict"],
        "overlap": (len(groups["conflict"]) / len(adr_elements)) if adr_elements else 0.0,
        "new_candidates_total": len(groups["new_candidates"]),
        "new_elements": new_elements,
        "created_by_change": created_by_change,
        "changed_paths": diff["paths"],
    }


# ===== 第3层：只套阈值 =====

def decide(
    features: dict,
    oracle: bool,
    tau1: float = DEFAULT_TAU1,
    tau_low: float = DEFAULT_TAU_LOW,
    tau_high: float = DEFAULT_TAU_HIGH,
) -> dict:
    """Apply thresholds to precomputed features."""
    if not oracle and features["overlap"] < tau1:
        return {"verdict": "ALIGN", "s2": None, "appeared": [], "reason": "overlap below tau1"}

    new = features["new_elements"]
    appeared = [n["term"] for n in new if not n["present_at_adoption"]]
    s2 = len(appeared) / len(new) if new else None

    if s2 is None:
        verdict, reason = "UNCERTAIN", "no new element that already exists at the cutoff"
    elif s2 >= tau_high:
        verdict, reason = "RECONSIDER", "most new elements appeared after the ADR"
    elif s2 <= tau_low:
        verdict, reason = "ENFORCE", "most new elements already existed when the ADR was adopted"
    else:
        verdict, reason = "UNCERTAIN", "S2 between the thresholds"

    return {"verdict": verdict, "s2": s2, "appeared": appeared, "reason": reason}


# ===== 对外接口：和LLM方法同样的签名与返回值 =====

def _explain(features: dict, decision: dict, oracle: bool) -> str:
    lines = [
        f"ADR adopted at {features['adoption_commit'][:10]} ({features['adoption_found_by']}); "
        f"elements taken from {'Context/Decision sections' if features['used_adr_sections'] else 'the full ADR'}.",
        f"ADR elements ({len(features['adr_elements'])}): {', '.join(features['adr_elements'][:30])}",
    ]
    if not oracle:
        lines.append(
            f"Overlap with the diff: {features['overlap']:.2f} "
            f"({len(features['conflict_elements'])} of {len(features['adr_elements'])} ADR elements; "
            f"tau1={DEFAULT_TAU1}): {features['conflict_elements']}"
        )
    if decision["verdict"] == "ALIGN":
        lines.append("Overlap is below tau1, so the change is treated as not touching the ADR.")
    else:
        used = [n["term"] for n in features["new_elements"]]
        s2 = "n/a" if decision["s2"] is None else f"{decision['s2']:.2f}"
        lines.append(
            f"New elements already in the repository at the cutoff: {used}; "
            f"created by this change itself (left out): {len(features['created_by_change'])}."
        )
        lines.append(
            f"S2 (share that appeared after the ADR) = {s2}: {decision['appeared']} "
            f"(tau_low={DEFAULT_TAU_LOW}, tau_high={DEFAULT_TAU_HIGH}); {decision['reason']}."
        )
    return "\n".join(lines)


def _run(snapshot: Snapshot, method: str, oracle: bool) -> AgentRunResult:
    features = compute_features(snapshot)
    decision = decide(features, oracle=oracle)
    return AgentRunResult(
        method=method,
        # 和LLM方法同样的结构化输出；heuristic的依据是元素是否存在，不是具体的commit或文件，所以evidence留空
        final_text=json.dumps(
            {
                "verdict": decision["verdict"],
                "rationale": _explain(features, decision, oracle),
                "evidence": [],
            },
            ensure_ascii=False,
        ),
        model="heuristic",
        trace=[{
            "step": 1,
            "usage": None,
            "tool_calls": [],
            "features": features,
            "decision": decision,
            "params": {
                "oracle": oracle,
                "tau1": DEFAULT_TAU1,
                "tau_low": DEFAULT_TAU_LOW,
                "tau_high": DEFAULT_TAU_HIGH,
            },
        }],
        input_tokens=0,
        output_tokens=0,
    )


def run_heuristic(snapshot: Snapshot, model=None, max_steps=None, verbose=False) -> AgentRunResult:
    """Full heuristic: lexical conflict check, then the S2 presence signal."""
    return _run(snapshot, "heuristic", oracle=False)


def run_heuristic_oracle(snapshot: Snapshot, model=None, max_steps=None, verbose=False) -> AgentRunResult:
    """Heuristic that is told a conflict exists; only decides ENFORCE/RECONSIDER/UNCERTAIN."""
    return _run(snapshot, "heuristic_oracle", oracle=True)
