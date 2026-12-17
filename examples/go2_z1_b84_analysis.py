"""Recompute height sweep and fixed-height paired regression from compact traces."""

import csv
import gzip
import json
import sys
from pathlib import Path
from statistics import mean
import numpy as np
from go2_z1_boundary import read, write
from go2_z1_b81_analysis import metrics, summarize
from phase_b84 import OLD, GRID, design


def arm_metrics(z):
    t, q, tau, J = z["t"], z["arm_q"], z["tau"], z["jac"]
    if not all(np.isfinite(x).all() for x in z.values()):
        raise ValueError("nonfinite data")
    np.testing.assert_array_equal(
        z["ids"], np.flatnonzero((t >= 3.5) & (t <= 5.5))[::5]
    )
    if (
        J.shape != (len(z["ids"]), 6, 6)
        or tau.shape != (len(t) - 1, 6)
        or q.shape != (len(t), 6)
    ):
        raise ValueError("invalid dimensions")
    peaks = np.abs(tau).max(axis=0)
    ratios = peaks / z["limits"]
    slack = np.minimum(q - z["lo"], z["hi"] - q).min(axis=0)
    # Translational Jacobian only, avoiding mixed angular and linear units.
    s = np.linalg.svd(J[:, :3, :], compute_uv=False)
    # Scale angular rows with a fixed 0.3 m characteristic length.
    scaled = J.copy()
    scaled[:, 3:] *= 0.3
    full = np.linalg.svd(scaled, compute_uv=False)
    hold = (t >= 4) & (t <= 5)
    v = dict(
        held_z_mm=(
            float(1000 * np.mean(z["base_z"][hold] - z["base_z"][0]))
            if hold.any()
            else None
        ),
        ratio=float(ratios.max()),
        peak_joint=int(ratios.argmax() + 1),
        slack_rad=float(slack.min()),
        near_joint=int(slack.argmin() + 1),
        sigma_min=float(s[:, -1].min()),
        cond_max=float((s[:, 0] / s[:, -1]).max()),
        full_sigma_min=float(full[:, -1].min()),
        full_cond_max=float((full[:, 0] / np.maximum(full[:, -1], 1e-15)).max()),
    )
    for i in range(6):
        v.update(
            {
                f"J{i+1}_Nm": float(peaks[i]),
                f"J{i+1}_ratio": float(ratios[i]),
                f"J{i+1}_rad_left": float(slack[i]),
            }
        )
    return v


def choose(rows):
    def score(h):
        group = [r for r in rows if r["height"] == h]
        if len(group) != 17:
            raise ValueError("incomplete scan")
        return sum(r["ok"] for r in group), sum(r["accepted"] for r in group), -abs(h)

    return max(GRID[1:], key=score)


def build(src, dest, scan_only=False):
    dest.mkdir(parents=True, exist_ok=True)
    compact = (src / "raw.json.gz").exists()
    raw, traces, requests = {}, {}, []
    if compact:
        with gzip.open(src / "raw.json.gz", "rt") as f:
            raw = json.load(f)
        traces = np.load(src / "traces.npz")
    with (OLD / "episodes.csv").open() as f:
        prior = {r["name"]: r for r in csv.DictReader(f) if r["arm"] == "xy"}
    base = read(OLD / "paired.json")
    scan, paired = [], []
    result = {}
    height = None
    for mode, rows in (("scan", scan), ("regression", paired)):
        root = src / ("b84" + mode)
        cfg = read(src / (mode + ".json") if compact else root / "config.json")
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
        if cfg["jobs"] != design(mode, height):
            raise ValueError("wrong schedule")
        if not compact:
            (dest / (mode + ".json")).write_bytes((root / "config.json").read_bytes())
        for c in cfg["jobs"]:
            name = c["name"]
            x, y = c["xy"]
            if not compact and read(root / name / "model.json") != c["expected"]:
                raise ValueError("incorrect prior")
            for h in c["heights"]:
                folder = root / name / f"z{h}"
                key = f"{mode}_{name}_{h}"
                if not compact:
                    stem = folder / f"BC_{x}_shift_5"
                    raw[key] = read(stem.with_suffix(".json"))
                    with (
                        np.load(stem.with_suffix(".npz")) as a,
                        np.load(folder / "arm.npz") as b,
                    ):
                        np.testing.assert_allclose(
                            a["target"], np.array(c["expected"]["target"])[:3, 3]
                        )
                        z = dict(
                            **b,
                            t=a["t"],
                            base_z=a["q"][:, 2],
                            tau=a["tau"][:, -6:],
                            arm_q=a["q"][:, -6:],
                            forces=a["forces"],
                        )
                    for k, v in z.items():
                        traces[key + k] = v
                else:
                    z = {
                        k: traces[key + k]
                        for k in (
                            "ids",
                            "jac",
                            "lo",
                            "hi",
                            "limits",
                            "t",
                            "base_z",
                            "tau",
                            "arm_q",
                            "forces",
                        )
                    }
                r = raw[key]
                if (r.get("height_mm", 0), r.get("lateral_mm", 0)) != (h, y):
                    raise ValueError("wrong action")
                v = metrics(r, x, z["forces"], z["t"])
                v.update(arm_metrics(z))
                np.testing.assert_allclose(v["ratio"], r["arm_peak"])
                if h == 0:
                    for k in (
                        "ok",
                        "tcp_mm",
                        "rmse_mm",
                        "margin_N",
                        "RL",
                        "RR",
                        "accepted",
                        "converged",
                        "iterations",
                    ):
                        np.testing.assert_allclose(
                            v[k], float(prior[name][k]), atol=1e-8, rtol=1e-9
                        )
                rows.append(
                    dict(
                        name=name,
                        d=c["d"],
                        kg=c["kg"],
                        dy=c["dy"],
                        arm=f"z{h}",
                        height=h,
                        y_mm=y,
                        **v,
                    )
                )
                for plan in r["plans"]:
                    requests.append(
                        dict(
                            mode=mode,
                            name=name,
                            height=h,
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
        write(dest / (mode + ".csv"), rows)
        if mode == "scan":
            height = choose(scan)
            result["height"] = height
            result["scan"] = summarize(scan, set(), [f"z{h}" for h in GRID])
            if scan_only:
                return result
    if compact:
        traces.close()
    else:
        with gzip.GzipFile(str(dest / "raw.json.gz"), "wb", mtime=0) as f:
            f.write(json.dumps(raw, allow_nan=False).encode())
        np.savez_compressed(dest / "traces.npz", **traces)
    pair = {(r["name"], r["height"]): r for r in paired}
    groups = {s: [] for s in ("lost", "retained", "rescued", "failed")}
    for name in prior:
        a, b = pair[name, 0], pair[name, height]
        status = (
            ("retained" if b["ok"] else "lost")
            if a["ok"]
            else ("rescued" if b["ok"] else "failed")
        )
        groups[status].append(name)
    for r in scan:
        if r["height"] in (0, height):
            other = pair[r["name"], r["height"]]
            if any(other[k] != v for k, v in r.items() if k != "solver_ms"):
                raise ValueError("scan and paired rollout mismatch")
    result["groups"] = groups
    result["oracle_only"] = sorted({r["name"] for r in scan if r["ok"]})
    shared = set(groups["retained"])
    result["all"] = summarize(paired, shared, ["z0", f"z{height}"])
    for arm, stats in result["all"].items():
        group = [r for r in paired if r["arm"] == arm]
        stats["ok_at3"] = sum(r["ok"] and r["margin_N"] >= 3 for r in group)
        stats["peak_ratio"] = max(r["ratio"] for r in group)
        stats["min_slack"] = min(r["slack_rad"] for r in group)
        for k in ("ratio", "slack_rad", "sigma_min", "cond_max", "held_z_mm"):
            stats[k] = mean(r[k] for r in group if r["name"] in shared)
    write(dest / "requests.csv", requests)
    (dest / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


if __name__ == "__main__":
    result = build(Path(sys.argv[1]), Path(sys.argv[2]), "--scan" in sys.argv)
    print(result["height"], result.get("groups"), result.get("all"))
