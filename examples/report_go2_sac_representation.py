"""Summarize saved L2-E3-A scores without retraining."""

import argparse
import json
from pathlib import Path
from statistics import mean


def summarize(report):
    result = {}
    for method, entries in report["runs"].items():
        if set(entries) != {"37", "38", "39"}:
            raise ValueError("incomplete seed set")
        result[method] = {}
        for step in ("704", "3000"):
            trials = [entry[step] for entry in entries.values()]
            stats = {
                k: mean(r[k] for r in trials)
                for k in (
                    "matches",
                    "pair_accuracy",
                    "regret",
                    "span_mm",
                    "distinct",
                    "centered_mae",
                    "lookup_error_mm",
                )
            }
            stats["pass_count"] = sum(r["passed"] for r in trials)
            stats["exact_count"] = sum(r["matches"] == 5 for r in trials)
            stats["choices"] = [t["best"] for t in trials]
            stats["endpoints"] = {}
            for goal in ("36", "44"):
                endpoints = [r["endpoints"][goal] for r in trials]
                stats["endpoints"][goal] = dict(
                    optimal_mae=None
                    if method == "F3"
                    else mean(abs(e["optimal_bias"]) for e in endpoints),
                    centered_mae=mean(e["centered_mae"] for e in endpoints),
                    min_margin=min(e["optimal_margin"] for e in endpoints),
                    mean_stride_bias=mean(e["stride_bias_mm"] for e in endpoints),
                    exact=sum(e["stride_bias_mm"] == 0 for e in endpoints),
                    lookup_mm=mean(e["lookup_error_mm"] for e in endpoints),
                )
            result[method][step] = stats
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    root = p.parse_args().directory
    summary = summarize(json.loads((root / "results.json").read_text()))
    (root / "summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2))
    for name, steps in summary.items():
        print(name, steps["704"]["pass_count"], steps["3000"])
