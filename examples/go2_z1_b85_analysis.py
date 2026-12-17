"""B8.5 paired audit from either raw simulation files or per-stage archives."""

import csv
import gzip
import json
import sys
from pathlib import Path
from statistics import mean
import numpy as np
from scipy.spatial.transform import Rotation
from go2_z1_boundary import read, write
from go2_z1_b81_analysis import metrics, summarize
from go2_z1_b84_analysis import arm_metrics
from go2_z1_b85_select import select
from go2_z1_b85_timing import timing
from phase_b85 import OLD, design

STAGES = ("diagnosis", "pitch", "roll", "regression")
ARMS = ("zero", "pitch", "both")
FIELDS = "ids jac lo hi limits t base_z arm_q tau forces applied modes quat".split()


def raw_case(folder, x, c):
    stem = folder / f"BC_{x}_shift_5"
    r = read(stem.with_suffix(".json"))
    with np.load(stem.with_suffix(".npz")) as a, np.load(folder / "arm.npz") as b:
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
            applied=a["applied"],
            modes=a["modes"],
            quat=a["q"][:, 3:7],
        )
    return r, z


def evaluate(c, arm, r, z):
    x, y = c["xy"]
    p, b = c["angles"][arm]
    if (r["pitch_deg"], r["roll_deg"], r["height_mm"], r.get("lateral_mm", 0)) != (
        p,
        b,
        30,
        y,
    ):
        raise ValueError("angle or translation mismatch")
    t = z["t"]
    v = metrics(r, x, z["forces"], t)
    v.update(arm_metrics({k: a for k, a in z.items() if k != "modes"}))
    np.testing.assert_allclose(v["ratio"], r["arm_peak"])
    v.update(timing(r, z))
    margin = 0.6 * z["forces"][:, :, 2] - np.abs(z["forces"][:, :, :2]).sum(2)
    for event in ("reject", "return", "force"):
        stamp = v[f"first_{event}_s"]
        v[f"margin_at_{event}"] = None
        v[f"J3_peak_to_{event}"] = None
        if stamp is not None:
            k = np.searchsorted(t[1:], stamp + 1e-9, side="right")
            if k:
                v[f"margin_at_{event}"] = float(margin[k - 1].min())
                v[f"J3_peak_to_{event}"] = float(np.abs(z["tau"][:k, 2]).max())
    hold = (t >= 4) & (t <= 5)
    angles = (
        Rotation.from_quat(z["quat"][hold]).as_euler("ZYX", degrees=True).mean(axis=0)
    )
    return dict(
        name=c["name"],
        arm=arm,
        d=c["d"],
        kg=c["kg"],
        dy=c["dy"],
        pitch=p,
        roll=b,
        actual_pitch=float(angles[1]),
        actual_roll=float(angles[2]),
        J3_headroom=float(z["limits"][2] - v["J3_Nm"]),
        **v,
    )


def report(rows):
    by = {(r["name"], r["arm"]): r for r in rows}
    names = sorted({r["name"] for r in rows})
    if len(by) != len(rows) or len(rows) != 225:
        raise ValueError("unpaired")
    shared = {n for n in names if all(by[n, a]["ok"] for a in ARMS)}
    result = summarize(rows, shared, ARMS)
    for arm in ARMS:
        q = result[arm]
        group = [r for r in rows if r["arm"] == arm]
        paired = [r for r in group if r["name"] in shared]
        q["rescued"] = [
            n for n in names if by[n, arm]["ok"] and not by[n, "zero"]["ok"]
        ]
        q["lost"] = [n for n in names if not by[n, arm]["ok"] and by[n, "zero"]["ok"]]
        q["ok_at3"] = sum(r["ok"] and r["margin_N"] >= 3 for r in group)
        q["max_J3_Nm"] = max(r["J3_Nm"] for r in group)
        q["min_J3_headroom"] = min(r["J3_headroom"] for r in group)
        q["max_J3_ratio"] = max(r["J3_ratio"] for r in group)
        q["peak_arm_ratio"] = max(r["ratio"] for r in group)
        q["min_joint_slack"] = min(r["slack_rad"] for r in group)
        q["early_returns"] = sum(
            r["first_return_s"] is not None and r["first_return_s"] < 8 for r in group
        )
        q["force_breaches"] = sum(r["first_force_s"] is not None for r in group)
        q["success_below3"] = q["ok"] - q["ok_at3"]
        for subset, items in (("rescued", q["rescued"]), ("lost", q["lost"])):
            if items:
                q[subset + "_at3"] = sum(by[n, arm]["margin_N"] >= 3 for n in items)
        if paired:
            for k in (
                "J3_Nm",
                "J3_headroom",
                "actual_pitch",
                "slack_rad",
                "sigma_min",
                "cond_max",
            ):
                q[k] = mean(r[k] for r in paired)
            q["imbalance"] = mean(abs(r["RL"] - r["RR"]) for r in paired)
            q["signed_roll"] = mean(
                float(np.sign(r["dy"]) * r["actual_roll"]) for r in paired if r["dy"]
            )
            for metric in ("J3_headroom", "margin_N", "tcp_mm"):
                diff = [r[metric] - by[r["name"], "zero"][metric] for r in paired]
                q[metric + "_change"] = dict(
                    up=sum(d > 1e-8 for d in diff), down=sum(d < -1e-8 for d in diff)
                )
    return result


def build(src, dest, stop="regression"):
    dest.mkdir(parents=True, exist_ok=True)
    with (OLD / "regression.csv").open() as f:
        prior = {r["name"]: r for r in csv.DictReader(f) if r["height"] == "30"}
    base = read(OLD / "regression.json")
    result = {}
    p = b = 0
    repeat = {}
    for stage in STAGES:
        rows, req, raw, traces = [], [], {}, {}
        root = src / ("b85" + stage)
        compact = (src / stage / "traces.npz").exists()
        if compact:
            root = src / stage
            with gzip.open(root / "raw.json.gz", "rt") as f:
                raw = json.load(f)
            traces = np.load(root / "traces.npz")
            extra = (
                np.load(root / "arm_states.npz")
                if (root / "arm_states.npz").exists()
                else None
            )
        cfg = read(root / "config.json")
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
        if cfg["jobs"] != design(stage, p, b):
            raise ValueError("schedule drift")
        for c in cfg["jobs"]:
            name = c["name"]
            if not compact and read(root / name / "model.json") != c["expected"]:
                raise ValueError("prior mismatch")
            for arm, (pitch, roll) in c["angles"].items():
                key = name + "_" + arm
                if compact:
                    z = {
                        k: (
                            extra
                            if extra is not None and k in ("arm_q", "quat", "base_z")
                            else traces
                        )[key + k]
                        for k in FIELDS
                    }
                else:
                    raw[key], z = raw_case(root / name / arm, c["xy"][0], c)
                    for k, a in z.items():
                        traces[key + k] = a
                r = raw[key]
                v = evaluate(c, arm, r, z)
                if pitch == roll == 0:
                    for k in (
                        "ok",
                        "tcp_mm",
                        "margin_N",
                        "J3_Nm",
                        "accepted",
                        "converged",
                        "iterations",
                    ):
                        np.testing.assert_allclose(
                            v[k], float(prior[name][k]), atol=1e-8, rtol=1e-9
                        )
                same = {k: a for k, a in v.items() if k not in ("solver_ms", "arm")}
                if repeat.setdefault((name, pitch, roll), same) != same:
                    raise ValueError("inconsistent repeat")
                rows.append(v)
                events = {e["sequence"]: e for e in r["deliveries"]}
                for plan in r["plans"]:
                    e = events[plan["seq"]]
                    req.append(
                        dict(
                            name=name,
                            arm=arm,
                            delivery=e["at"],
                            accepted=e["accepted"],
                            reason=e.get("reason"),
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
        out = dest / stage
        out.mkdir(exist_ok=True)
        if compact:
            traces.close()
            if extra is not None:
                extra.close()
        else:
            (out / "config.json").write_bytes((root / "config.json").read_bytes())
            with gzip.GzipFile(str(out / "raw.json.gz"), "wb", mtime=0) as f:
                f.write(json.dumps(raw, allow_nan=False).encode())
            if stage == "regression":
                states = {
                    k: traces.pop(k)
                    for k in list(traces)
                    if k.endswith(("arm_q", "quat", "base_z"))
                }
                np.savez_compressed(out / "arm_states.npz", **states)
            np.savez_compressed(out / "traces.npz", **traces)
        write(out / "episodes.csv", rows)
        write(out / "requests.csv", req)
        if stage in ("pitch", "roll"):
            angle, scores = select(rows, stage)
            if stage == "pitch":
                p = angle
            else:
                b = angle
            result[stage] = dict(angle=angle, scores=scores)
        elif stage == "diagnosis":
            result[stage] = sum(r["order"] == "reject < return < force" for r in rows)
        else:
            result["all"] = report(rows)
        if stage == stop:
            break
    (dest / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:])
