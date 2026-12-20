"""Summarize a complete N1 sweep, keeping physics and solver gates separate."""

import argparse
import json
import statistics
from itertools import product
from pathlib import Path

CASES = ("A3-5", "A3-10", "A42-5", "control-5")


def summarize(report):
    runs = report["runs"]
    grid = {(s, h, i) for s, h, i in product(CASES, ("warm", "cold"), range(5))}
    index = {(r["snapshot"], r["start"], r["method"]): r for r in runs}
    if len(index) != len(runs) or set(index) != grid:
        raise ValueError("incomplete or duplicate experiment")
    for case in CASES:
        if len({r["sha256"] for r in runs if r["snapshot"] == case}) != 1:
            raise ValueError("snapshot mismatch")
    lines = [
        "|快照|方法|热/冷通过|物理通过|最小摆动高 mm|最小摩擦裕度 N|"
        "最大动力学残差|最大轨迹差|热/冷 ms|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for case, i in product(CASES, range(5)):
        pair = [index[case, start, i] for start in ("warm", "cold")]
        for r in pair:
            if (
                [x["row"] for x in r["rows"]] != [0, 1, 2]
                or min(r["times_ms"]) <= 0
                or statistics.median(r["times_ms"]) != r["median_ms"]
            ):
                raise ValueError("row or timing mismatch")
        rows = pair[0]["rows"] + pair[1]["rows"]
        if any(x["passed"] != (not x["failed"]) for x in rows):
            raise ValueError("inconsistent verdict")

        def metric(k, fn, fmt):
            vals = [x[k] for x in rows]
            return "—" if None in vals else format(fn(vals), fmt)

        counts = "/".join(str(sum(x["passed"] for x in r["rows"])) for r in pair)
        physical = sum(not (set(x["failed"]) - {"solver"}) for x in rows)
        ms = "/".join(format(r["median_ms"], ".1f") for r in pair)
        lines.append(
            "|"
            + "|".join(
                [
                    case,
                    f"N1-{i}",
                    counts,
                    f"{physical}/6",
                    metric("min_swing_mm", min, ".3f"),
                    metric("friction_margin_N", min, ".3f"),
                    metric("dynamics_residual", max, ".2e"),
                    metric("rollout_gap", max, ".2e"),
                    ms,
                ]
            )
            + "|"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("report", type=Path)
    print(summarize(json.loads(p.parse_args().report.read_text())))
