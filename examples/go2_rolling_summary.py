"""Aggregate startup and online solves separately, counting certified fallback as failure."""

import csv
import json
import sys
from itertools import product
from pathlib import Path
from statistics import mean, median


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def summarize(folder, device="cpu"):
    data = []
    for budget in (1, 2, 4, 8):
        rows = json.loads((folder / f"{device}_{budget}qp.json").read_text())
        assert len(rows) == 198
        assert all(
            r["budget"] == budget and 0 <= r["restored"] <= r["attempts"] < budget for r in rows
        )
        assert all(
            r["valid"] == (r["fresh"] or r["backup"]) and not (r["backup"] and r["fresh"])
            for r in rows
            if r["k"]
        )
        data.extend(rows)
    summaries = []
    for b, g, m in product((1, 2, 4, 8), ("walk", "trot"), ("cold", "shift", "reference")):
        a = [r for r in data if r["budget"] == b and r["gait"] == g and r["method"] == m]
        assert sorted((r["kg"], r["k"]) for r in a) == list(product((0.0, 1.5, 3.0), range(11)))
        startup = [r for r in a if not r["k"]]
        online = [r for r in a if r["k"]]
        assert all(
            r["touchdown"] == (r["k"] in (3, 8)) and r["release"] == (r["k"] in (4, 9))
            for r in online
        )
        valid = [r for r in online if r["valid"]]
        loads = (0.0, 1.5, 3.0)

        def count(k):
            return sum(r[k] for r in online)

        def rate(k):
            return mean(r[k] for r in online)

        summaries.append(
            dict(
                budget=b,
                gait=g,
                start=m,
                startup=sum(r["fresh"] for r in startup),
                online=len(online),
                fresh=count("fresh"),
                fallback=count("backup"),
                stops=len(online) - len(valid),
                uninterrupted=sum(all(r["fresh"] for r in online if r["kg"] == w) for w in loads),
                landing_fresh=sum(r["fresh"] and r["touchdown"] for r in online),
                release_fresh=sum(r["fresh"] and r["release"] for r in online),
                recovery_attempts=rate("attempts"),
                accepted_recoveries=rate("restored"),
                qp_failures=count("qp_failures"),
                tracking_small=count("small"),
                median_tracking=median(r["tracking"] for r in online),
                mean_base_error_mm=mean(r["base_error_mm"] for r in valid),
                peak_base_error_mm=max(r["base_error_mm"] for r in valid),
                mean_final_displacement_mm=mean(
                    r["displacement_mm"] for r in online if r["k"] == 10
                ),
            )
        )
    return summaries


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    write(folder / "summary.csv", summarize(folder))
