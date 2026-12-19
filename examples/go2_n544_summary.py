"""Aggregate raw N5.4.4 pairs, excluding bootstrap and separating warmed cycles."""

import json
import sys
from pathlib import Path
from statistics import mean, median

from examples.go2_n53_report import render
from examples.go2_n53_summary import summarize


def run(folder):
    summarize(folder)
    render(folder)

    def read(name):
        return json.loads((folder / (name + ".json")).read_text())

    steps = read("meta")["steps"]
    pairs = [[read(f"k{k}_{i}") for i in range(2)] for k in range(1, steps + 1)]
    delta = [read(f"delta{k}") for k in range(1, steps + 1)]
    graphs = [read("k0_1")["graph_count"]] + [b["graph_count"] for _, b in pairs]
    last_build = max([0] + [i for i in range(1, len(graphs)) if graphs[i] != graphs[i - 1]])

    def times(rows):
        a, b = zip(*rows, strict=True)
        left = [r["wall_ms"] for r in a]
        right = [r["wall_ms"] for r in b]
        return dict(
            n=len(rows),
            total_s=[sum(left) / 1000, sum(right) / 1000],
            median_ms=[median(left), median(right)],
            aggregate=sum(left) / sum(right),
            median_ratio=median(x / y for x, y in zip(left, right, strict=True)),
        )

    def counts(rows):
        return {
            key: sum(sum(r[key]) for r in rows)
            for key in ("fresh", "valid", "backup", "restored", "qp_failures")
        } | dict(
            mean_base_mm=mean(v for r in rows for v in r["base_error_mm"]),
            max_violation=max(max(r["violation"]) for r in rows),
        )

    angles = [
        (x, y)
        for a, b in pairs
        for u, v in zip(a["alphas"], b["alphas"], strict=True)
        for x, y in zip(u, v, strict=True)
    ]
    totals = dict(
        graphs=graphs,
        online=times(pairs),
        warm=times(pairs[last_build:]) if last_build < steps else None,
        outcomes=[counts(rows) for rows in zip(*pairs, strict=True)],
        changed={i + 1: d["changed"] for i, d in enumerate(delta) if d["changed"]},
        alpha_changes=sum(x != y for x, y in angles),
        alpha_total=len(angles),
        first_u_abs=max(max(d["first_u_by_env"]) for d in delta),
        max_abs={key: max(d["max_abs"][key] for d in delta) for key in delta[0]["max_abs"]},
    )
    (folder / "totals.json").write_text(json.dumps(totals, indent=2, allow_nan=False))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
