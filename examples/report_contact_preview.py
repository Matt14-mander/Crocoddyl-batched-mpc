"""Recompute stage summaries and audit the complete frozen-snapshot grid."""

import argparse
import json
import math
from pathlib import Path

from benchmark_contact_preview import SHA, STAGES, TICKS, summarize


def audit(data):
    if data["snapshot_sha256"] != SHA or data["repeats"] < 1:
        raise ValueError("unexpected input")
    grid = {(b, t) for b in (8, 32, 128) for t in (2, 5, 10, 20, 30)}
    rows = []
    for r in data["results"]:
        b, t = r["batch"], r["nodes"]
        if (b, t) not in grid:
            raise ValueError("duplicate or unexpected configuration")
        grid.remove((b, t))
        expected = {(rep, k) for rep in range(data["repeats"]) for k in TICKS}
        for s in r["samples"]:
            key = (s["repeat"], s["tick"])
            if key not in expected:
                raise ValueError("unexpected sample")
            expected.remove(key)
            if not 0 <= s["success"] <= s["usable"] <= b:
                raise ValueError("status counts")
            if not all(
                math.isfinite(s[k]) and s[k] > 0 for k in (*STAGES, "plain_ms", "profile_ms")
            ):
                raise ValueError("invalid timing")
            if sum(s[k] for k in STAGES) > s["profile_ms"] * 1.02:
                raise ValueError("stage accounting")
        if expected:
            raise ValueError("incomplete repeats")
        stats = summarize(r["samples"], b)
        if any(r[k] != v for k, v in stats.items()):
            raise ValueError("summary mismatch")
        rows.append(r)
    if grid:
        raise ValueError("incomplete grid")
    return sorted(rows, key=lambda r: (r["batch"], r["nodes"]))


def table(rows):
    yield (
        "| B | T | wall ms | P95 ms | input | maps | build | qp | verify | output | "
        "largest | share | usable | usable/s |"
    )
    yield "|---:" * 14 + "|"
    for r in rows:
        p = r["parts_ms"]
        parts = " | ".join(f"{p[k]['mean']:.2f}" for k in STAGES)
        key = r["bottleneck"]
        yield (
            f"| {r['batch']} | {r['nodes']} | {r['plain_ms']['mean']:.2f} | "
            f"{r['plain_ms']['p95']:.2f} | {parts} | {key} | {p[key]['share_pct']:.1f}% | "
            f"{100 * r['usable'] / r['attempted']:.2f}% | {r['usable_s']:.2f} |"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    print("\n".join(table(audit(json.loads(args.report.read_text())))))
