"""Audit scheduled episodes and summarize trigger-to-reply timings."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from whole_body_m21 import delayed, design


def audit(task):
    c, period, b, k, control, delay, path = task
    row = json.loads((path / "result.json").read_text())
    log = json.loads(next(path.glob("BC*.json")).read_text())
    events = row.pop("events")
    plans = log["plans"]
    delivery = log["deliveries"]
    n = 8000 // period
    assert (row["name"], row["period"], row["boot"], row["k"], row["control"], row["latency"]) == (
        c["name"],
        period,
        b,
        k,
        control,
        delay,
    )
    assert len(events) == len(plans) == len(delivery) == n == row["requests"]
    assert sum(d["accepted"] for d in delivery) == row["accepted"]
    for i, (e, p, d) in enumerate(zip(events, plans, delivery, strict=True)):
        assert e["cap"] == (b if not i else k) and 0 < e["iters"] == p["iters"] <= e["cap"]
        assert d["sequence"] == p["seq"] == i + 1 and abs(e["t"] - i * period / 1000) < 1e-7
    ages = [d["age_s"] * 1000 for d in delivery]
    fail = next((p for p in plans if not p["valid"]), None)
    return dict(
        **row,
        age_min_ms=min(ages),
        age_max_ms=max(ages),
        first_iters=events[0]["iters"],
        online_converged=sum(p["converged"] for p in plans[1:]),
        repairs=sum(e["repair"] for e in events),
        first_invalid_s=fail["t"] if fail else None,
        invalid_tcp_mm=1000 * fail["plan_tcp_m"] if fail else None,
    )


def summary(rows, n):
    block = [r for r in rows if int(r["workers"]) == n]
    assert len(block) == 120
    for run in {r["run"] for r in block}:
        assert [int(r["step"]) for r in block if r["run"] == run] == list(range(40))
    x = np.array([float(r["ms"]) for r in block if int(r["step"])])
    assert len(x) == 117 and np.isfinite(x).all() and min(x) > 0
    return dict(
        workers=n,
        online_batches=len(x),
        plans_s=1000 * max(n, 1) / x.mean(),
        p50_ms=np.median(x),
        p95_ms=np.percentile(x, 95),
        p99_ms=np.percentile(x, 99),
        over_200=int(sum(x > 200)),
    )


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    root, trace, d = map(Path, sys.argv[1:])
    d.mkdir(parents=True, exist_ok=True)
    with (trace / "ipc.csv").open() as f:
        rows = list(csv.DictReader(f))
    write(d / "throughput.csv", [summary(rows, n) for n in (0, 1, 2, 4, 8)])
    write(d / "ipc.csv", rows)
    write(d / "episodes.csv", [audit(t) for t in [*design(root), *delayed(root)]])
