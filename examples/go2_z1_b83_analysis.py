"""Audit B8.3, including matched subset outcomes and response calibration."""

import csv
import json
import gzip
from pathlib import Path
import sys
import numpy as np
from go2_z1_boundary import read, write
from go2_z1_b81_analysis import metrics, summarize
from phase_b83 import OLD, design


def build(src, dest):
    dest.mkdir(parents=True, exist_ok=True)
    compact = (src / "raw.json.gz").exists()
    raw, traces = {}, {}
    if compact:
        with gzip.open(src / "raw.json.gz", "rt") as f:
            raw = json.load(f)
        traces = np.load(src / "traces.npz")
    with (OLD / "episodes.csv").open() as f:
        prior = {r["name"]: r for r in csv.DictReader(f) if r["arm"] == "rear"}
    rows, cal, requests, probe = [], [], [], []
    base = read(OLD / "config.json")
    for mode, folder, output in [
        ("calibrate", "b83cal", cal),
        ("paired", "b83pair", rows),
        ("probe", "b83probe", probe),
    ]:
        root = src / folder
        if mode == "probe":
            jobs = read(src / "probe.json" if compact else root / "jobs.json")
            if len(jobs) != 16:
                raise ValueError("missing exploratory run")
            cfg = dict(base, jobs=jobs)
        else:
            cfg = read(src / (mode + ".json") if compact else root / "config.json")
        if mode != "probe" and cfg["jobs"] != design(mode):
            raise ValueError("changed plan")
        for k in (
            "baseline",
            "manifest",
            "settings",
            "versions",
            "model",
            "method",
            "cap",
            "init",
            "latency_s",
        ):
            if cfg[k] != base[k]:
                raise ValueError(k)
        if not compact:
            file = root / ("jobs.json" if mode == "probe" else "config.json")
            (dest / (mode + ".json")).write_bytes(file.read_bytes())
        for c in cfg["jobs"]:
            name = c["name"]
            if not compact:
                raw[name] = read(root / name / "model.json")
            if mode != "calibrate" and raw[name] != c["expected"]:
                raise ValueError("prior mismatch")
            for arm, (x, y) in c["xy"].items():
                key = name + "_" + arm
                if not compact:
                    stem = root / name / arm / f"BC_{x}_shift_5"
                    raw[key] = read(stem.with_suffix(".json"))
                    with np.load(stem.with_suffix(".npz")) as z:
                        np.testing.assert_allclose(
                            z["target"], np.asarray(raw[name]["target"])[:3, 3]
                        )
                        traces[key] = z["forces"]
                        traces[key + "_t"] = z["t"]
                        traces[key + "_y"] = z["q"][:, 1]
                r = raw[key]
                if r.get("lateral_mm", 0) != y:
                    raise ValueError("lateral action mismatch")
                t = traces[key + "_t"]
                q = traces[key + "_y"]
                hold = (t >= 4) & (t <= 5)
                v = metrics(r, x, traces[key], t)
                if arm == "rear" or (arm == "xy" and y == 0):
                    for k in (
                        "ok",
                        "tcp_mm",
                        "rmse_mm",
                        "margin_N",
                        "FL",
                        "FR",
                        "RL",
                        "RR",
                        "accepted",
                        "requests",
                        "converged",
                        "iterations",
                    ):
                        np.testing.assert_allclose(
                            v[k], float(prior[name][k]), rtol=1e-9, atol=1e-8
                        )
                output.append(
                    dict(
                        name=name,
                        d=c["d"],
                        kg=c["kg"],
                        dy=c["dy"],
                        arm=arm,
                        y_mm=y,
                        held_y_mm=(
                            float(1000 * np.mean(q[hold] - q[0]))
                            if hold.any()
                            else None
                        ),
                        **v,
                    )
                )
                for plan in r["plans"]:
                    requests.append(
                        dict(
                            name=name,
                            arm=arm,
                            **{
                                k: plan[k]
                                for k in (
                                    "seq",
                                    "t",
                                    "valid",
                                    "converged",
                                    "iters",
                                    "solver_ms",
                                    "gap",
                                )
                            },
                            failures="|".join(plan["failures"]),
                        )
                    )
    if compact:
        traces.close()
    else:
        with gzip.GzipFile(str(dest / "raw.json.gz"), "wb", mtime=0) as f:
            f.write(json.dumps(raw, allow_nan=False).encode())
        np.savez_compressed(dest / "traces.npz", **traces)
    by = {(r["name"], r["arm"]): r for r in rows}
    pairs = []
    for name in prior:
        a, b = by[name, "rear"], by[name, "xy"]
        status = {
            (0, 0): "failed",
            (0, 1): "rescued",
            (1, 1): "retained",
            (1, 0): "lost",
        }[a["ok"], b["ok"]]
        pairs.append(
            dict(
                name=name,
                status=status,
                x_mm=b["bias"],
                y_mm=b["y_mm"],
                **{
                    p + k: r[k]
                    for p, r in [("old_", a), ("new_", b)]
                    for k in (
                        "held_y_mm",
                        "tcp_mm",
                        "rmse_mm",
                        "margin_N",
                        "RL",
                        "RR",
                        "accepted",
                        "converged",
                        "fail",
                    )
                },
            )
        )
    groups = {
        k: [r["name"] for r in pairs if r["status"] == k]
        for k in ("failed", "rescued", "retained", "lost")
    }
    shared = set(groups["retained"])
    result = dict(groups=groups, all=summarize(rows, shared, ("rear", "xy")))
    for arm in ("rear", "xy"):
        group = [r for r in rows if r["arm"] == arm]
        result["all"][arm].update(
            success_below3=sum(r["ok"] and r["margin_N"] < 3 for r in group),
            success_at3=sum(r["ok"] and r["margin_N"] >= 3 for r in group),
            imbalance=float(
                np.mean([abs(r["RL"] - r["RR"]) for r in group if r["name"] in shared])
            ),
        )
    for status in ("rescued", "failed"):
        subset = [r for r in rows if r["name"] in groups[status]]
        if subset:
            result[status] = summarize(subset, set(groups[status]), ("rear", "xy"))
    delta = {(r["name"], r["y_mm"]): r["RL"] - r["RR"] for r in cal}
    result["slope_N_per_mm"] = float(
        np.mean([(delta[n, 10] - delta[n, -10]) / 20 for n, y in delta if not y])
    )
    for k, items in (
        ("calibration", cal),
        ("probe", probe),
        ("episodes", rows),
        ("pairs", pairs),
        ("requests", requests),
    ):
        write(dest / (k + ".csv"), items)
    (dest / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


if __name__ == "__main__":
    s = build(*map(Path, sys.argv[1:]))
    print(s["all"], s["groups"]["rescued"], s["groups"]["lost"], s["slope_N_per_mm"])
