"""Paired H1 archive audit, no native solver or held-out data required."""

import sys, csv, json
from pathlib import Path
import numpy as np
from phase_b92e import freeze, LOCK, OLD, HERE, read, sha, write
from go2_z1_b92f2g_analysis import check_call, force_metrics, timing

ARMS = {"scaled5": 5, "scaled50": 50, "G4": 5}
G = OLD.with_name("go2_z1_b92f2g_2026-12-18_window")


def frozen(root):
    cfg = read(root / "config.json")
    source, wins = freeze()
    if (
        cfg["runner"] != sha(HERE / "go2_z1_b92f2h1.py")
        or cfg["baseline"] != LOCK
        or cfg["wins"] != wins
    ):
        raise ValueError("baseline")
    for f, h in cfg["scripts"].items():
        if sha(HERE / f) != h:
            raise ValueError(f)
    if cfg["scripts"]["go2_z1_b92f2g_window.py"] != read(G / "methods.json")["script"]:
        raise ValueError("G4")
    if cfg["protocol"] != source["protocol"]:
        raise ValueError("protocol")
    for c, s in zip(cfg["jobs"], source["jobs"], strict=True):
        s.pop("choice", None)
        s["actions"] = {"scaled": s["actions"]["scaled"]}
        if c != s:
            raise ValueError("job")
    with (OLD / "episodes.csv").open() as stream:
        history = {r["name"]: r for r in csv.DictReader(stream) if r["arm"] == "scaled"}
    if len(cfg["jobs"]) != 75 or set(history) != {c["name"] for c in cfg["jobs"]}:
        raise ValueError("grid")
    return cfg["jobs"], history


def fallback(z):
    modes = z["modes"]
    applied = z["applied"]
    np.testing.assert_allclose(applied, 0.01 + np.arange(525) * 0.02, atol=1e-8, rtol=0)
    mask = modes == "return_to_standing"
    starts = applied[mask & ~np.r_[False, mask[:-1]]]
    # The last scheduled request starts at 7.5 s and covers 24 x 50 ms.
    before = applied < 8.7 - 1e-8
    return dict(
        early_returns=int(sum(starts < 8.7 - 1e-8)),
        before8=int(sum(starts < 8.0)),
        early_return_s=float((mask & before).sum() * 0.02),
        return_s=float(mask.sum() * 0.02),
        scheduled_return=int(np.any(abs(starts - 8.71) < 1e-8)),
        standing_mid_s=float(
            ((modes == "standing") & before & (applied >= 0.26)).sum() * 0.02
        ),
    )


def audit(root, c, history, mode):
    cap = ARMS[mode]
    name = c["name"]
    folder = root / name / mode
    stem = f"BC_{c['actions']['scaled'][0]}_shift_{cap}"
    files = read(folder / "done.json")
    required = {stem + ".npz", stem + ".json", "joints.npz"}
    if mode == "G4":
        required.add("audit_5.json")
    if set(files) != required or any(sha(folder / f) != h for f, h in files.items()):
        raise ValueError("digest")
    r = read(folder / (stem + ".json"))
    action = [
        r["mm"],
        r.get("lateral_mm", 0),
        r["height_mm"],
        r["pitch_deg"],
        r["roll_deg"],
    ]
    if action != c["actions"]["scaled"] or (r["method"], r["init"], r["cap"]) != (
        "BC",
        "shift",
        cap,
    ):
        raise ValueError("intervention")
    with (
        np.load(folder / (stem + ".npz")) as f,
        np.load(folder / "joints.npz") as bounds,
    ):
        z = dict(f)
        limits = dict(bounds)
    if not all(np.isfinite(v).all() for k, v in z.items() if k != "modes") or not all(
        np.isfinite(v).all() for v in limits.values()
    ):
        raise ValueError("nonfinite")
    np.testing.assert_allclose(z["target"], np.array(c["expected"]["target"])[:3, 3])
    np.testing.assert_allclose(
        z["t"],
        np.r_[
            0.0,
            (
                np.arange(525)[:, None] * 0.02 + [0.002, 0.007, 0.01, 0.015, 0.02]
            ).ravel(),
        ],
        atol=1e-8,
        rtol=0,
    )
    if r["requests"] != 16 or len(r["plans"]) != 16 or len(r["deliveries"]) != 16:
        raise ValueError("schedule")
    foot = force_metrics(z["forces"], z["t"])
    q = z["q"][:, 7:]
    slack = np.minimum(q.min(0) - limits["lo"], limits["hi"] - q.max(0))
    tau = limits["torque"] - abs(z["tau"]).max(0)
    vel = limits["velocity"] - limits["vmax"]
    for k, m in [
        ("joint_position_violation", slack),
        ("joint_velocity_violation", vel),
        ("torque_violation", tau),
    ]:
        np.testing.assert_allclose(max(0.0, -m.min()), r["metrics"][k], atol=1e-9)
    joints = {}
    for j in range(6):
        for label, v in [("rad", slack), ("Nm", tau), ("rad_s", vel)]:
            joints[f"J{j+1}_{label}_left"] = float(v[j - 6])
    peak = r["original_task_tcp_peak_m"] * 1000
    hold = float(np.linalg.norm(z["hold_tcp"] - z["target"], axis=1).max() * 1000)
    np.testing.assert_allclose(hold, r["hold_error_mm"])
    ok = bool(
        r["passed"]
        and r["integrated_duration_s"] >= 10.4999
        and peak <= 5
        and hold <= 5
    )
    if ok != r["complete"]:
        raise ValueError("complete")
    old = history[name]
    if mode == "scaled5":
        for field, value in [
            ("tcp_mm", peak),
            ("margin_N", foot["margin_N"]),
            ("J3_headroom", tau[-4]),
            ("accepted", r["accepted"]),
            ("ok", int(ok)),
        ]:
            np.testing.assert_allclose(
                float(old[field]), value, atol=1e-8, rtol=0, err_msg=name + field
            )
    if mode == "G4" and not int(old["ok"]):
        with np.load(G / name / mode / (stem + ".npz")) as prior:
            for k in ("q", "tau", "forces", "guidance"):
                np.testing.assert_allclose(z[k], prior[k], atol=1e-9, rtol=0)
    key = dict(name=name, d=c["d"], kg=c["kg"], dy=c["dy"], mode=mode, cap=cap)
    requests = []
    logs = read(folder / "audit_5.json")["calls"] if mode == "G4" else [None] * 16
    accepted = set()
    for i, (v, e, a) in enumerate(zip(r["plans"], r["deliveries"], logs, strict=True)):
        if (
            v["seq"] != i + 1
            or e["sequence"] != i + 1
            or v["t"] != i * 0.5
            or abs(e["completed_at"] - v["t"] - 0.25) > 1e-8
            or not 1 <= v["iters"] <= cap
        ):
            raise ValueError("request")
        if a is not None:
            check_call(mode, i, a, v, e, accepted)
        if e["accepted"] and (
            not v["valid"]
            or v["gap"] > 1e-6
            or max(v["violations"].values()) > 1e-6
            or v["plan_tcp_m"] > 0.005
        ):
            raise ValueError("gates")
        requests.append(
            dict(
                **key,
                seq=i + 1,
                t=v["t"],
                accepted=int(e["accepted"]),
                reason=e.get("reason"),
                failures="|".join(v["failures"]),
                converged=int(v["converged"]),
                iters=v["iters"],
                gap=v["gap"],
                solver_ms=v["solver_ms"],
                total_ms=v["total_ms"],
                plan_tcp_mm=1000 * v["plan_tcp_m"],
                repaired=int(bool(a and a["repaired"])),
                retained=int(bool(a and a["retained"])),
                post_attempt=int(bool(a and a["post"])),
                projection_error=a["error"] if a else "",
                qp_failed=a["qp_failed"] + a["post_failed"] if a else 0,
            )
        )
    if r["accepted"] != sum(t["accepted"] for t in requests):
        raise ValueError("delivery")
    row = dict(
        **key,
        old_ok=int(old["ok"]),
        ok=int(ok),
        strict=int(ok and min(foot["margin_N"], tau[-4]) >= 3),
        failures="|".join(r["failures"]),
        accepted=r["accepted"],
        tcp_mm=peak,
        rmse_mm=r["original_task_tcp_rmse_m"] * 1000,
        hold_mm=hold,
        J3_headroom=float(tau[-4]),
        arm_rad=float(min(slack[-6:])),
        arm_rad_s=float(min(vel[-6:])),
        arm_Nm=float(min(tau[-6:])),
        all_rad=float(min(slack)),
        all_rad_s=float(min(vel)),
        all_Nm=float(min(tau)),
        **foot,
        **joints,
        **fallback(z),
        **timing(r, z),
    )
    return row, requests, z["q"][0], limits


def compare(rows, req):
    pairs = {(r["name"], r["mode"]): r for r in rows}
    names = sorted({r["name"] for r in rows})
    if (
        len(names) != 75
        or len(rows) != len(pairs)
        or set(pairs) != {(n, m) for n in names for m in ARMS}
    ):
        raise ValueError("unpaired")
    if len(req) != 3600 or {(t["name"], t["mode"], t["seq"]) for t in req} != {
        (n, m, i) for n, m in pairs for i in range(1, 17)
    }:
        raise ValueError("requests")
    stats = {}
    diffs = []
    for n in names:
        a, b, g = [pairs[n, m] for m in ARMS]
        if a["ok"] != a["old_ok"]:
            raise ValueError("historical mismatch")
        item = dict(
            name=n,
            old_ok=a["ok"],
            status=(
                ("kept" if g["ok"] else "lost")
                if a["ok"]
                else ("saved" if g["ok"] else "failed")
            ),
            scaled5_strict=a["strict"],
            scaled50_strict=b["strict"],
            G4_strict=g["strict"],
        )
        for f in (
            "tcp_mm",
            "hold_mm",
            "J3_headroom",
            "margin_N",
            "FL",
            "FR",
            "RL",
            "RR",
            "arm_rad",
            "accepted",
            "early_returns",
        ):
            item.update({m + "_" + f: pairs[n, m][f] for m in ARMS})
            item[f + "_G4_minus_50"] = g[f] - b[f]
        diffs.append(item)
    for mode in ARMS:
        group = [pairs[n, mode] for n in names]
        calls = [t for t in req if t["mode"] == mode]
        success = [r for r in group if r["ok"]]
        base = [r for r in group if r["old_ok"]]
        stats[mode] = s = dict(
            completed=len(success),
            strict=sum(r["strict"] for r in group),
            lost=[r["name"] for r in base if not r["ok"]],
            saved=[r["name"] for r in success if not r["old_ok"]],
            strict_lost=[
                r["name"]
                for r in group
                if pairs[r["name"], "scaled5"]["strict"] and not r["strict"]
            ],
            strict_gained=[
                r["name"]
                for r in group
                if not pairs[r["name"], "scaled5"]["strict"] and r["strict"]
            ],
            force_breaches=sum(r["first_force_s"] is not None for r in group),
            joint_breaches=sum(
                min(r["all_rad"], r["all_rad_s"], r["all_Nm"]) < -1e-6 for r in group
            ),
            early_episodes=sum(r["early_returns"] > 0 for r in group),
            all16=sum(r["accepted"] == 16 for r in group),
            early_seconds=sum(r["early_return_s"] for r in group),
            scheduled=sum(r["scheduled_return"] for r in group),
            mid_standing=sum(r["standing_mid_s"] for r in group),
            original70_peak=max(r["tcp_mm"] for r in base),
            original70_mean_peak=float(np.mean([r["tcp_mm"] for r in base])),
            original70_margin=min(r["margin_N"] for r in base),
        )
        for f in (
            "accepted",
            "converged",
            "repaired",
            "retained",
            "post_attempt",
            "qp_failed",
        ):
            s[f] = sum(t[f] for t in calls)
        s["projection_error"] = sum(bool(t["projection_error"]) for t in calls)
        s["accepted_max_gap"] = max(t["gap"] for t in calls if t["accepted"])
        for f in ("total_ms", "solver_ms", "iters"):
            vals = [t[f] for t in calls]
            s[f] = dict(
                mean=float(np.mean(vals)),
                p95=float(np.percentile(vals, 95)),
                max=max(vals),
                over250=sum(v > 250 for v in vals),
            )
        for f in (
            "tcp_mm",
            "rmse_mm",
            "hold_mm",
            "J3_headroom",
            "FL",
            "FR",
            "RL",
            "RR",
            "margin_N",
            "all_rad",
            "all_rad_s",
            "all_Nm",
            "arm_rad",
            "arm_rad_s",
            "arm_Nm",
        ):
            vals = [r[f] for r in group]
            s[f] = dict(
                min=min(vals),
                mean=float(np.mean(vals)),
                p95=float(np.percentile(vals, 95)),
                max=max(vals),
                argmin=names[int(np.argmin(vals))],
                argmax=names[int(np.argmax(vals))],
            )
    return stats, diffs


def build(root):
    cases, history = frozen(root)
    rows = []
    req = []
    for c in cases:
        for mode in ARMS:
            r, t, q0, lim = audit(root, c, history, mode)
            if mode == "scaled5":
                x0 = q0
                bounds = lim
            else:
                np.testing.assert_array_equal(x0, q0)
                for k in ("lo", "hi", "velocity", "torque"):
                    np.testing.assert_array_equal(bounds[k], lim[k])
            rows.append(r)
            req.extend(t)
    stats, diffs = compare(rows, req)
    return rows, req, stats, diffs


def save(dest, rows, req, stats, diffs):
    write(dest / "episodes.csv", rows)
    write(dest / "requests.csv", req)
    write(dest / "paired.csv", diffs)
    (dest / "summary.json").write_text(json.dumps(stats, indent=2, allow_nan=False))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    rows, req, stats, diffs = build(root)
    save(root, rows, req, stats, diffs)
    for mode, s in stats.items():
        print(mode, s["completed"], s["strict"], s["accepted"], s["lost"], s["saved"])
