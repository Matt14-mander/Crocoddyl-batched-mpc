"""Audit raw G4 traces independently of H1's cap-5-only done manifest."""

import csv
import json
import sys
from pathlib import Path
from statistics import mean, median

from whole_body_m1 import ROOT
from whole_body_m1_analysis import write
from whole_body_m16 import BUDGETS, audit_run, cases, design, schedule


def group(rows, group):
    n = len(rows)
    completed = [r for r in rows if r["ok"]]
    return dict(
        group=group,
        n=n,
        **{
            k: sum(r[k] for r in rows)
            for k in (
                "ok",
                "strict",
                "accepted",
                "converged",
                "iters",
                "cap",
                "repair",
                "retained",
                "qp_failed",
                "raw_invalid",
            )
        },
        tcp=mean(r["tcp_mm"] for r in rows),
        max_tcp=max(r["tcp_mm"] for r in rows),
        rmse=mean(r["rmse"] for r in rows),
        ms=median(r["solver_ms"] for r in rows),
        margin=mean(r["margin_N"] for r in completed) if completed else None,
        min_margin=min((r["margin_N"] for r in completed), default=None),
        **{
            "min_" + k: min(r[k] for r in rows)
            for k in ("j3", "torque", "pos", "speed", "normal_min")
        },
    )


def collect(root, jobs, tasks):
    results = []
    requests = []
    for n, k, label in tasks:
        folder = root / n / f"{label}_{k}"
        r = audit_run(jobs[n], k, label, folder)
        log = json.loads(next(folder.glob("BC*.json")).read_text())
        calls = json.loads((folder / f"audit_{k}.json").read_text())["calls"]
        if abs(r["duration"] - 10.5) > 1e-6:
            raise ValueError(folder)
        for i, (q, p, e) in enumerate(zip(calls, log["plans"], log["deliveries"], strict=True)):
            if not 1 <= p["iters"] <= k or abs(e["completed_at"] - p["t"] - 0.25) > 1e-8:
                raise ValueError(folder)
            requests.append(
                dict(
                    name=n,
                    label=label,
                    budget=k,
                    seq=i + 1,
                    t=p["t"],
                    x=r["path"][i][0],
                    z=r["path"][i][2],
                    pitch=r["path"][i][3],
                    iters=q["iterations"],
                    accepted=int(e["accepted"]),
                    converged=int(p["converged"]),
                    repair=int(q["repaired"]),
                    retained=int(q["retained"]),
                    tcp_mm=p["plan_tcp_m"] * 1000,
                    reason=e.get("reason"),
                    failures="|".join(p["failures"]),
                    solver_ms=q["solver_ms"],
                    qp_failed=q["qp_failed"] + q["post_failed"],
                    raw_invalid=int(not q["raw_ok"]),
                    prepare_ms=q["prepare_ms"],
                    post_ms=q["post_ms"],
                )
            )
        r.pop("path")
        results.append(r)
    return results, requests


def regression(rows):
    with (ROOT / "go2_z1_m0_2026-12-20/replay.csv").open() as f:
        prior = {r["name"]: r for r in csv.DictReader(f)}
    result = []
    for row in rows:
        prev = prior[row["name"]]
        result.append(
            dict(
                name=row["name"],
                old_strict=int(prev["strict"]),
                strict=row["strict"],
                **{
                    "delta_" + key: row[key] - float(prev[key])
                    for key in ("margin_N", "tcp_mm", "accepted", "iters", "converged")
                },
            )
        )
    return result


def main(root, dest, mode):
    jobs = {
        c["name"]: c
        for c in json.loads((ROOT / "go2_z1_b92f2h1_2026-12-18/config.json").read_text())["jobs"]
    }
    hard = cases()
    tasks = design("boundary", jobs)
    if mode == "budget":
        tasks = list(dict.fromkeys(tasks + design(mode, jobs)))
    data, req = collect(root, jobs, tasks)
    dest.mkdir(exist_ok=True, parents=True)

    def subset(label, k=5, hard_only=True):
        rows = [
            r
            for r in data
            if r["label"] == label and r["budget"] == k and (not hard_only or r["name"] in hard)
        ]
        if {r["name"] for r in rows} != set(hard if hard_only else jobs):
            raise ValueError((label, k))
        return rows

    fixed = subset("fixed", 5, False)
    write(dest / "regression.csv", regression(fixed))
    stats = [group(fixed, "all_fixed5")]
    for label in ["x-10", "x-12.5", "x-15", "x-17.5", "x-20"]:
        stats.append(group(subset(label), label))
    if mode == "budget":
        paired = []
        for k in BUDGETS:
            arms = {}
            for label in ("fixed", "deep", "phased"):
                rows = subset(label, k)
                stats.append(group(rows, f"{label}_{k}"))
                arms[label] = {r["name"]: r for r in rows}
            for name in hard:
                a, b, c = (arms[label][name] for label in ("fixed", "deep", "phased"))
                paired.append(
                    dict(
                        name=name,
                        budget=k,
                        any_strict=any(r["strict"] for r in (a, b, c)),
                        deep_strict=b["strict"],
                        phased_strict=c["strict"],
                        **{
                            "delta_" + key: c[key] - b[key]
                            for key in (
                                "margin_N",
                                "tcp_mm",
                                "rmse",
                                "iters",
                                "converged",
                                "qp_failed",
                            )
                        },
                    )
                )
        write(dest / "paired.csv", paired)
    write(dest / "episodes.csv", data)
    write(dest / "requests.csv", req)
    write(dest / "summary.csv", stats)
    paths = {label: schedule(label) for label in sorted({r["label"] for r in data})}
    (dest / "schedules.json").write_bytes(json.dumps(paths).encode())
    print(len(data), len(req))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
