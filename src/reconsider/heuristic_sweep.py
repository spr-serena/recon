"""
Sensitivity analysis for the heuristic thresholds.

    python -m reconsider.heuristic_sweep runs/<tag>
    python -m reconsider.heuristic_sweep runs/<tag> --all-cases

Reads the features already stored in runs/<tag>/heuristic*/<case>/repeat_1/
trace.json and re-applies decide() over a grid of thresholds. No git calls,
no API calls. The pre-registered defaults are marked with *, the best cell
with ^. The table shows how much threshold tuning could help at most, so the
reported result does not depend on having picked thresholds after seeing labels.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from reconsider.data.cases import load_split
from reconsider.methods.heuristic import (
    DEFAULT_TAU1,
    DEFAULT_TAU_HIGH,
    DEFAULT_TAU_LOW,
    decide,
)


# (tau_low, tau_high) 组合：列
BANDS = [(0.1, 0.5), (0.2, 0.6), (0.3, 0.7), (0.4, 0.8), (0.2, 0.8), (0.3, 0.5), (0.5, 0.5)]
# tau1：行（只用于非oracle版本）
TAU1S = [0.0, 0.05, 0.1, 0.2, 0.3]


def _load(run_dir: Path, method: str) -> dict[str, dict]:
    features = {}
    for trace_path in sorted((run_dir / method).glob("*/repeat_1/trace.json")):
        trace = json.loads(trace_path.read_text(encoding="utf-8"))
        if trace.get("status") == "ok" and trace["steps"]:
            features[trace["case_id"]] = trace["steps"][0]["features"]
    return features


def _accuracy(features, labels, oracle, tau1, tau_low, tau_high) -> int:
    return sum(
        decide(f, oracle=oracle, tau1=tau1, tau_low=tau_low, tau_high=tau_high)["verdict"] == labels[c]
        for c, f in features.items()
    )


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(prog="python -m reconsider.heuristic_sweep")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument(
        "--all-cases", action="store_true",
        help="Use every case the heuristics ran on, not only the cases counted in the report.",
    )
    parser.add_argument(
        "--split", default=None,
        help="Use only the cases of this split in cases/splits.json (e.g. dev, test).",
    )
    args = parser.parse_args(argv)
    split_cases = (
        set(load_split(Path(__file__).resolve().parents[2] / "cases", args.split)) if args.split else None
    )

    manifest = json.loads((args.run_dir / "manifest.json").read_text(encoding="utf-8"))
    labels = {c: e["expected_verdict"] for c, e in manifest["cases"].items()}
    counted = {c for c, e in manifest["cases"].items() if e["status"] == "included"}
    default_band = (DEFAULT_TAU_LOW, DEFAULT_TAU_HIGH)

    out = []
    for method, oracle in (("heuristic_oracle", True), ("heuristic", False)):
        features = _load(args.run_dir, method)
        if not args.all_cases:
            features = {c: f for c, f in features.items() if c in counted}
        if split_cases is not None:
            features = {c: f for c, f in features.items() if c in split_cases}
        if not features:
            continue
        n = len(features)

        tau1s = [DEFAULT_TAU1] if oracle else TAU1S
        grid = {
            (t, band): _accuracy(features, labels, oracle, t, *band)
            for t in tau1s for band in BANDS
        }
        best = max(grid.values())

        out.append(f"## {method} ({n} cases)\n")
        header = ["tau1" if not oracle else "", *[f"{lo}–{hi}" for lo, hi in BANDS]]
        out.append("| " + " | ".join(header) + " |")
        out.append("|" + "|".join("---" for _ in header) + "|")
        for t in tau1s:
            row = [str(t) if not oracle else "accuracy"]
            for band in BANDS:
                k = grid[(t, band)]
                mark = ("*" if (t, band) == (DEFAULT_TAU1, default_band) else "") + ("^" if k == best else "")
                row.append(f"{k}/{n}{mark}")
            out.append("| " + " | ".join(row) + " |")
        out.append("")

    out.append(
        "Columns are tau_low–tau_high (S2 ≤ tau_low → ENFORCE, S2 ≥ tau_high → RECONSIDER, "
        "in between → UNCERTAIN).  \n"
        f"`*` = pre-registered defaults (tau1={DEFAULT_TAU1}, tau_low={DEFAULT_TAU_LOW}, "
        f"tau_high={DEFAULT_TAU_HIGH}); `^` = best in the grid."
    )
    text = "\n".join(out) + "\n"
    out_path = args.run_dir / (f"heuristic_sweep_{args.split}.md" if args.split else "heuristic_sweep.md")
    out_path.write_text(text, encoding="utf-8")
    print(text)
    print(f"Saved {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
