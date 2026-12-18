"""Generate stratified summaries and paired endpoint differences from N3.2 raw files."""

import csv
import json
import sys
from pathlib import Path
from statistics import mean

from crocoddyl_batched_mpc.models.go2_multistep import GRID

FACTORS = ("T", "mu", "floor", "kg")
MEASURES = (
    "cost",
    "qp_iterations",
    "delta_tau",
    "normal_margin",
    "cone_margin",
    "torque_margin",
    "min_height_mm",
    "min_apex_mm",
    "anchor_mm",
    "impact_speed",
    "impulse_Ns",
)
FLAGS = ("accepted", "fddp_converged", "feasible", "qp_converged", "settled", "clear", "all_gates")
EVENTS = ("impact_ok", "anchor_ok", "approach_ok", "impulse_ok")


def summarize(folder):
    groups = []
    paired = []
    data = []
    for T in (10, 20, 30):
        rows = json.loads((folder / f"cuda_{T}.json").read_text())
        assert len(rows) == len(GRID) and all(r["T"] == T for r in rows)
        assert {(r["gait"], r["mu"], r["floor"], r["kg"]) for r in rows} == set(GRID)
        data.extend(rows)
    for gait in ("walk", "trot"):
        cases = [r for r in data if r["gait"] == gait]
        for factor in FACTORS:
            levels = sorted({r[factor] for r in cases})
            for level in levels:
                a = [r for r in cases if r[factor] == level]
                groups.append(
                    dict(
                        gait=gait,
                        factor=factor,
                        level=level,
                        n=len(a),
                        events=sum(r["T"] // 5 for r in a),
                        **{k: sum(r[k] for r in a) for k in FLAGS + EVENTS},
                        **{"mean_" + k: mean(r[k] for r in a) for k in MEASURES},
                    )
                )
            if factor == "T":
                continue

            def index(level):
                return {
                    tuple(r[k] for k in FACTORS if k != factor): r
                    for r in cases
                    if r[factor] == level
                }

            a, b = index(levels[0]), index(levels[-1])
            assert a.keys() == b.keys()
            for name in MEASURES + ("settled", "feasible", "clear"):
                d = [b[k][name] - a[k][name] for k in a]
                paired.append(
                    dict(
                        gait=gait,
                        factor=factor,
                        low=levels[0],
                        high=levels[-1],
                        metric=name,
                        n=len(d),
                        mean_change=mean(d),
                        min_change=min(d),
                        max_change=max(d),
                    )
                )
    return groups, paired


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    for name, rows in zip(("summary", "paired"), summarize(folder)):
        with (folder / f"{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
