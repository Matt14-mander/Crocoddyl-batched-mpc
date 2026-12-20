"""Pair every requested trial, retaining controller aborts and estimating delay."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from go2_z1_goals import GoalSampler, load
from whole_body_m1 import ROOT
from whole_body_m1_analysis import write
from whole_body_m18 import design, m


def audit(c, label, out):
    p = next(out.glob("BC*.json"))
    log = json.loads(p.read_text())
    first = next((i for i, e in enumerate(log["deliveries"]) if not e["accepted"]), None)
    q = log["plans"][first] if first is not None else None
    row = dict(
        name=c["name"],
        label=label,
        kg=c["kg"],
        ok=log["complete"],
        strict=False,
        duration=log["integrated_duration_s"],
        accepted=log["accepted"],
        tcp_mm=1000 * log["original_task_tcp_peak_m"],
        failures="|".join(log["failures"]),
        abort="",
        margin=None,
        j3=None,
        iters=None,
        converged=None,
        first_reject=None if q is None else first + 1,
        first_tcp=None if q is None else 1000 * q["plan_tcp_m"],
        first_gap=None if q is None else q["gap"],
        first_converged=None if q is None else q["converged"],
        first_max_violation=None if q is None else max(q["violations"].values()),
        first_failures="" if q is None else "|".join(q["failures"]),
        return_ticks=log["modes"].get("return_to_standing", 0),
    )
    if log["termination"]:
        row["abort"] = log["termination"]["reason"]
        if row["ok"]:
            raise ValueError("abort")
    else:
        raw = m.base.audit_run(c, 5, "phased", out)
        saved = json.loads((out / "metrics.json").read_text())
        for k in ("margin_N", "iters", "j3", "strict", "accepted", "converged", "ok"):
            if raw[k] != saved[k]:
                raise ValueError((out, k))
        if any(e["cap"] != 5 for e in saved["events"]):
            raise ValueError("cap")
        row.update(
            margin=raw["margin_N"],
            strict=raw["strict"],
            j3=raw["j3"],
            iters=raw["iters"],
            converged=raw["converged"],
        )
    return row


def main(root, dest, synced_root=None):
    dest.mkdir(parents=True, exist_ok=True)
    jobs = json.loads((ROOT / "go2_z1_b92f2h1_2026-12-18/config.json").read_text())["jobs"]
    mass = []
    space = []
    traces = []
    with (ROOT / "go2_z1_m17_2026-12-20/spatial.csv").open() as f:
        prior = {r["name"]: r for r in csv.DictReader(f) if r["label"] == "space"}
    for mode in ("scan", "paired", "synced", "spatial"):
        for c, label, out in design(
            mode, jobs, synced_root if mode == "synced" and synced_root else root
        ):
            row = audit(c, label, out)
            if "goal" in c:
                h, r, b = c["goal"]
                old = prior.get(c["name"], {})
                row.update(
                    height=h,
                    radius=r,
                    bearing=b,
                    old_ok=old.get("ok"),
                    old_strict=old.get("strict"),
                    old_stage=old.get("stage"),
                )
                space.append(row)
                continue
            kind, delta, method = label.split("_")
            dm = float(delta) / 1000
            row.update(kind=kind, delta=dm, method=method, delay_ms=None, mae=None)
            if method != "scan":
                t, est = np.array(json.loads((out / "estimate.json").read_text())).T
                onset = 0 if kind == "bias" else 3.5
                if np.any(np.diff(t) <= 0) or np.any(abs(est[t < onset]) > 1e-7):
                    raise ValueError("causality")
                active = t >= onset
                hit = np.flatnonzero(active & (abs(est - dm) < 0.01))
                if len(hit):
                    row["delay_ms"] = 1000 * (t[hit[0]] - onset)
                end = t >= onset + 0.25
                if end.any():
                    row["mae"] = abs(est[end] - dm).mean()
                for stamp, value in zip(t[active][:26], est[active][:26], strict=True):
                    traces.append(
                        dict(
                            name=c["name"],
                            label=label,
                            elapsed=stamp - onset,
                            delta=dm,
                            estimate=value,
                        )
                    )
            mass.append(row)
    write(dest / "loads.csv", mass)
    write(dest / "estimates.csv", traces)
    write(dest / "closed_loop.csv", space)
    stations = {}
    for r in space:
        if r["label"] == "ablate" or not r["strict"]:
            continue
        key = (r["kg"], r["height"], r["bearing"])
        stations.setdefault(key, []).append(r)
    write(
        dest / "stations.csv",
        [max(stations[k], key=lambda r: (r["margin"], -r["tcp_mm"])) for k in sorted(stations)],
    )
    # Only templates which passed with the new reference and standard residual.
    valid = {
        (r["height"], r["radius"], r["bearing"], r["kg"])
        for r in space
        if r["label"] != "ablate" and r["strict"]
    }
    allowed = [r for r in load() if (r["height"], r["radius"], r["bearing"], r["kg"]) in valid]
    if len(allowed) != len(valid):
        raise ValueError("workspace template mismatch")
    gen = GoalSampler(seed=18, rows=allowed)
    goals = gen.sample(512)
    with (dest / "warmup.jsonl").open("w", newline="") as f:
        for g in goals:
            f.write(json.dumps(g, allow_nan=False) + "\n")
    print(len(mass), len(space), len(valid), len(allowed))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
