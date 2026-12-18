"""Validate the paired N4.5–7 grid and export human-readable CSVs."""

import csv
import json
import sys
from pathlib import Path
from statistics import mean


def key(r):
    return tuple(r[k] for k in ("gait", "mu", "floor", "kg"))


def write(path, rows):
    with path.open("w", newline="") as file:
        w = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def summarize(folder):
    results = {path.stem: json.loads(path.read_text()) for path in folder.glob("*.json")}
    base = results["cpu_baseline"]
    assert len(base) == len(set(map(key, base))) == 54
    failures = []
    for i, r in enumerate(base):
        if r["ok"]:
            continue
        assert r["gait"] == "walk"
        flags = [
            k
            for k, tol in (
                ("force", 1e-7),
                ("torque", 1e-7),
                ("retained", 2e-9),
                ("landing", 2e-9),
                ("anchor", 1e-7),
            )
            if r[k] > tol
        ]
        failures.append(
            dict(
                mu=r["mu"],
                floor=r["floor"],
                kg=r["kg"],
                violations="+".join(flags),
                force_N=r["force"],
                retained_Ns=r["retained"],
                landing_Ns=r["landing"],
                event_guard_count=r["impulse_ok"],
                **{
                    name: rows[i]["feasible"] and rows[i]["ok"]
                    for name, rows in sorted(results.items())
                },
            )
        )
    assert len(failures) == 21
    summary = []
    for name, rows in sorted(results.items()):
        assert list(map(key, rows)) == list(map(key, base))
        for gait in ("walk", "trot"):
            a = [r for r in rows if r["gait"] == gait]
            valid = [r for r in a if r["feasible"] and r["ok"]]
            if name.split("_", 1)[1] in ("early", "motion", "joint", "adaptive"):
                for r in valid:
                    assert (
                        r["slip"] <= 0.0800001
                        and -0.2400001 <= r["vz_min"] <= r["vz_max"] <= -0.0049999
                    )
                    assert (
                        r["unload"] <= 30.0000001
                        and r["low"] >= 0.9999999
                        and r["peak"] >= 4.9999999
                    )
            summary.append(
                dict(
                    run=name,
                    gait=gait,
                    n=len(a),
                    original=sum(r["ok"] for r in a),
                    feasible=len(valid),
                    last_qp=sum(r["qp"] for r in a),
                    tracking_small=sum(
                        r["qp"] and r.get("tracking", r["step"]) <= 0.001 for r in valid
                    ),
                    **{
                        "mean_" + k: mean(r.get(k, 0) for r in a)
                        for k in (
                            "cost",
                            "slip",
                            "unload",
                            "low",
                            "peak",
                            "restored",
                            "qp_failures",
                        )
                    },
                )
            )
    write(folder / "walk_failures.csv", failures)
    write(folder / "summary.csv", summary)


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
