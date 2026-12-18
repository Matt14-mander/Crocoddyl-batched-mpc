"""Recompute local-search outcomes and choose offline teachers without rewarding early returns."""

import csv, gzip, json, sys
from pathlib import Path
from statistics import mean
import numpy as np
from phase_b92f1 import plan
from phase_b92f1_refine import refine
from phase_b92e import OLD, read, write
from go2_z1_b92b_analysis import raw_case, evaluate, FIELDS


def eligible(r):
    return bool(
        r["ok"]
        and r["slack_rad"] >= 0
        and r["ratio"] <= 1
        and r["first_force_s"] is None
    )


def strict(r):
    return eligible(r) and min(r["margin_N"], r["J3_headroom"]) >= 3


def select(group):
    base = next(r for r in group if r["arm"] == "scaled")
    usable = [
        r
        for r in group
        if eligible(r)
        and (not eligible(base) or r["J3_headroom"] >= min(3, base["J3_headroom"]))
    ]
    if not usable:
        return base
    return max(
        usable,
        key=lambda r: (
            strict(r),
            r["margin_N"],
            r["J3_headroom"],
            r["accepted"],
            -r["tcp_mm"],
        ),
    )


def stats(rows):
    passed = [r for r in rows if eligible(r)]
    delays = [
        1000 * (r["first_force_s"] - r["first_reject_s"])
        for r in rows
        if r["first_force_s"] is not None and r["first_reject_s"] is not None
    ]
    result = dict(
        n=len(rows),
        ok=sum(r["ok"] for r in rows),
        eligible=len(passed),
        strict=sum(strict(r) for r in rows),
        min_slack_rad=min(r["slack_rad"] for r in rows),
        max_torque_fraction=max(r["ratio"] for r in rows),
        min_J3_Nm=min(r["J3_headroom"] for r in rows),
        position_breaches=sum(r["slack_rad"] < 0 for r in rows),
        torque_breaches=sum(r["ratio"] > 1 for r in rows),
        force_breaches=sum(r["first_force_s"] is not None for r in rows),
        rejected_episodes=sum(r["accepted"] < 16 for r in rows),
        reject_before_force=sum(d > 0 for d in delays),
        force_minus_reject_ms=[min(delays), max(delays)] if delays else None,
        early_returns=sum(
            r["first_return_s"] is not None and r["first_return_s"] < 8 for r in rows
        ),
        **{
            k: sum(r[k] for r in rows)
            for k in ("requests", "accepted", "converged", "iterations")
        },
    )
    if passed:
        result["completed_mean"] = {
            k: mean(r[k] for r in passed)
            for k in (
                "tcp_mm",
                "rmse_mm",
                "hold_mm",
                "margin_N",
                "FL",
                "FR",
                "RL",
                "RR",
                "J3_headroom",
                "slack_rad",
            )
        }
        result["completed_peak_mm"] = max(r["tcp_mm"] for r in passed)
    return result


def report(rows, cfg):
    by = {(r["name"], r["arm"]): r for r in rows}
    expected = {(c["name"], a) for c in cfg["jobs"] for a in c["order"]}
    if set(by) != expected or len(rows) != len(expected):
        raise ValueError("missing or repeated episode")
    baseline = []
    winners = []
    comparison = []
    for c in cfg["jobs"]:
        n = c["name"]
        group = [by[n, a] for a in c["order"]]
        b = by[n, "scaled"]
        w = select(group)
        baseline.append(b)
        winners.append(w)
        comparison.append(
            dict(
                name=n,
                candidates=len(group),
                completed=sum(eligible(r) for r in group),
                winner=w["arm"] if eligible(w) else "unresolved",
                baseline_ok=b["ok"],
                selected_ok=w["ok"],
                strict=int(strict(w)),
                **{k: w[k] for k in ("bias", "y", "height", "pitch", "roll")},
                delta_N=(
                    w["margin_N"] - b["margin_N"]
                    if eligible(w) and eligible(b)
                    else None
                ),
                **{
                    prefix + k: r[k]
                    for prefix, r in (("base_", b), ("best_", w))
                    for k in (
                        "margin_N",
                        "tcp_mm",
                        "hold_mm",
                        "J3_headroom",
                        "ratio",
                        "slack_rad",
                        "accepted",
                        "converged",
                    )
                },
            )
        )
    result = dict(
        all_candidates=stats(rows),
        heavy_reach=stats([r for r in rows if r["d"] == 270 and r["kg"] == 3.5]),
        coarse=stats([r for r in rows if not r["arm"].startswith("balance_")]),
        fine=stats([r for r in rows if r["arm"].startswith("balance_")]),
        scaled=stats(baseline),
        selected=stats(winners),
        improved=[r["name"] for r in comparison if (r["delta_N"] or 0) > 1e-6],
        rescued=[
            r["name"] for r in comparison if not r["baseline_ok"] and r["selected_ok"]
        ],
        unresolved=[r["name"] for r in comparison if not r["selected_ok"]],
    )
    return result, comparison, [r for r in winners if eligible(r)]


def combined():
    cfg = plan()
    second = {c["name"]: c for c in refine()["jobs"]}
    for c in cfg["jobs"]:
        if c["name"] in second:
            extra = second[c["name"]]
            c["actions"].update(extra["actions"])
            c["order"].extend(extra["order"])
    return cfg


def build(src, dest):
    for folder, intended in (("", plan()), ("fine", refine())):
        for root in (src, dest):
            if intended != read(root / folder / "config.json"):
                raise ValueError("plan mismatch")
    cfg = combined()
    with (OLD / "episodes.csv").open() as f:
        base = {r["name"]: r for r in csv.DictReader(f) if r["arm"] == "scaled"}
    rows = []
    raw = {}
    compact = (src / "runs.json.gz").exists()
    if compact:
        with gzip.open(src / "runs.json.gz", "rt") as f:
            raw = json.load(f)
    for c in cfg["jobs"]:
        n = c["name"]
        file = n + ".npz"
        traces = np.load(src / file) if compact else {}
        if not compact:
            raw[n] = read(src / n / "model.json")
        if raw[n] != c["expected"]:
            raise ValueError(n)
        for a in c["order"]:
            key = n + "_" + a
            if compact:
                z = {k: traces[a + "_" + k] for k in FIELDS}
            else:
                folder = src / "fine" if a.startswith("balance_") else src
                if read(folder / n / "model.json") != c["expected"]:
                    raise ValueError("model mismatch")
                raw[key], z = raw_case(folder / n / a, c["actions"][a][0], c)
                traces.update({a + "_" + k: v for k, v in z.items()})
            row = evaluate(c, a, raw[key], z)
            if a == "scaled":
                for k in (
                    "ok",
                    "tcp_mm",
                    "margin_N",
                    "J3_headroom",
                    "slack_rad",
                    "ratio",
                    "accepted",
                    "converged",
                ):
                    np.testing.assert_allclose(
                        row[k], float(base[n][k]), atol=1e-6, rtol=0
                    )
            rows.append(row)
        if compact:
            traces.close()
        else:
            np.savez_compressed(dest / file, **traces)
    if not compact:
        with gzip.GzipFile(str(dest / "runs.json.gz"), "wb", mtime=0) as f:
            f.write(json.dumps(raw, allow_nan=False).encode())
    result, comparison, teachers = report(rows, cfg)
    write(dest / "episodes.csv", rows)
    write(dest / "comparison.csv", comparison)
    write(dest / "teachers.csv", teachers)
    (dest / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(result)


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
