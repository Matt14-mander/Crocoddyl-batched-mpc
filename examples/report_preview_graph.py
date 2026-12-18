"""Validate and summarize a complete L1.5-C1/C2 benchmark."""

import json
import math
import sys
from pathlib import Path
from statistics import mean

from benchmark_contact_preview import SHA, TICKS
from benchmark_preview_graph import ITER


def audit(data):
    if data["sha"] != SHA or data["iterations"] != 16:
        raise ValueError("unexpected input or QP budget")
    grid = {(b, t) for b in (8, 32, 128) for t in (5, 10)}
    for r in data["results"]:
        b = r["batch"]
        key = b, r["nodes"]
        if key not in grid:
            raise ValueError("duplicate or unexpected configuration")
        grid.remove(key)
        samples = r["samples"]
        if tuple(s["tick"] for s in samples) != TICKS:
            raise ValueError("snapshot coverage")
        for i, s in enumerate(samples):
            if s["usable"] != b or s["graph_first"] != bool(i % 2):
                raise ValueError("availability or order")
            if set(s["parts_ms"]) != set(ITER) | {"init", "final"} or not math.isclose(
                sum(s["parts_ms"].values()), s["instrumented_qp_ms"], rel_tol=0.01
            ):
                raise ValueError("stage accounting")
        for k in (
            "plain_ms",
            "graph_ms",
            "plain_qp_ms",
            "graph_qp_ms",
            "instrumented_ms",
            "instrumented_qp_ms",
        ):
            vals = [s[k] for s in samples]
            if not all(math.isfinite(v) and v > 0 for v in vals) or mean(vals) != r["stats"][k]:
                raise ValueError("timing mismatch")
        for k in samples[0]["parts_ms"]:
            vals = [s["parts_ms"][k] for s in samples]
            if (
                not all(math.isfinite(v) and v >= 0 for v in vals)
                or mean(vals) != r["stats"]["parts_ms"][k]
            ):
                raise ValueError("stage mismatch")
    if grid:
        raise ValueError("incomplete grid")
    return data["results"]


if __name__ == "__main__":
    for r in audit(json.loads(Path(sys.argv[1]).read_text())):
        a = r["stats"]
        values = [a[k] for k in ("plain_qp_ms", "graph_qp_ms", "plain_ms", "graph_ms")]
        q, g, p, m = values
        print(
            r["batch"],
            r["nodes"],
            *(round(v, 2) for v in (*values, q / g, p / m, 1000 * r["batch"] / m)),
        )
        print({k: round(v, 2) for k, v in a["parts_ms"].items()})
