"""Separate solver convergence, accepted plans and executed contact margins."""

import sys, json, csv
from pathlib import Path
import numpy as np
from phase_b92f2a import plan, CAPS
from phase_b92e import OLD, read, write
from go2_z1_b81_analysis import force_metrics
from go2_z1_b85_timing import timing


def audit(c, cap, r, z, limits):
    if (r["method"], r["init"], r["cap"]) != ("BC", "shift", cap) or [
        r["mm"],
        r.get("lateral_mm", 0),
        r["height_mm"],
        r["pitch_deg"],
        r["roll_deg"],
    ] != c["actions"]["scaled"]:
        raise ValueError("intervention mismatch")
    np.testing.assert_allclose(z["target"], np.array(c["expected"]["target"])[:3, 3])
    t = z["t"]
    np.testing.assert_allclose(t[-1], r["integrated_duration_s"])
    foot = force_metrics(z["forces"], t)
    np.testing.assert_allclose(
        max(0, -foot["margin_N"], 2 - foot["normal_min"], foot["normal_max"] - 200),
        r["metrics"]["force_violation"],
        atol=1e-10,
    )
    peak = r["original_task_tcp_peak_m"] * 1000
    ok = bool(
        r["passed"]
        and peak <= 5
        and t[-1] >= 10.4999
        and r["hold_error_mm"] is not None
        and r["hold_error_mm"] <= 5
    )
    if ok != r["complete"]:
        raise ValueError("completion mismatch")
    events = {e["sequence"]: e for e in r["deliveries"]}
    if (
        r["requests"] != 16
        or set(events) != set(range(1, 17))
        or [p["seq"] for p in r["plans"]] != list(range(1, 17))
    ):
        raise ValueError("request schedule")
    req = []
    for p in r["plans"]:
        event = events[p["seq"]]
        if (
            not 1 <= p["iters"] <= cap
            or not np.isfinite([p["gap"], p["solver_ms"], p["total_ms"]]).all()
        ):
            raise ValueError("invalid solve")
        np.testing.assert_allclose(event["completed_at"] - p["t"], 0.25)
        req.append(
            dict(
                name=c["name"],
                dy=c["dy"],
                cap=cap,
                seq=p["seq"],
                t=p["t"],
                iters=p["iters"],
                accepted=int(event["accepted"]),
                converged=int(p["converged"]),
                gap=p["gap"],
                plan_friction=p["violations"]["friction"],
                solver_ms=p["solver_ms"],
                total_ms=p["total_ms"],
                failures="|".join(p["failures"]),
            )
        )
    q = z["q"][:, -6:]
    if sum(v["accepted"] for v in req) != r["accepted"]:
        raise ValueError("delivery mismatch")
    slack = float(np.minimum(q - limits["lo"], limits["hi"] - q).min())
    tau = np.abs(z["tau"][:, -6:]).max(0)
    np.testing.assert_allclose((tau / limits["limits"]).max(), r["arm_peak"])
    j3 = float(limits["limits"][2] - tau[2])
    return (
        dict(
            name=c["name"],
            dy=c["dy"],
            cap=cap,
            ok=int(ok),
            strict=int(ok and min(j3, foot["margin_N"]) >= 3),
            accepted=r["accepted"],
            converged=sum(v["converged"] for v in req),
            iterations=sum(v["iters"] for v in req),
            gap_max=max(v["gap"] for v in req),
            tcp_mm=peak,
            hold_mm=r["hold_error_mm"],
            rmse_mm=1000 * r["original_task_tcp_rmse_m"],
            J3_headroom=j3,
            slack_rad=slack,
            arm_ratio=r["arm_peak"],
            **foot,
            **timing(r, z),
        ),
        req,
    )


def summarize(rows, req):
    if (
        len(rows) != 20
        or len({(r["name"], r["cap"]) for r in rows}) != 20
        or len(req) != 320
    ):
        raise ValueError("incomplete grid")
    out = {}
    for cap in CAPS:
        a = [r for r in rows if r["cap"] == cap]
        b = [r for r in req if r["cap"] == cap]
        if len(a) != 5 or len(b) != 80:
            raise ValueError("unpaired cap")
        gap = np.array([p["gap"] for p in b])
        stats = dict(
            rescued_dy=[r["dy"] for r in a if r["ok"]],
            strict=sum(r["strict"] for r in a),
            accepted=sum(p["accepted"] for p in b),
            converged=sum(p["converged"] for p in b),
            unconverged_accepted=sum(p["accepted"] and not p["converged"] for p in b),
            iterations=sum(p["iters"] for p in b),
            cap_hits=sum(p["iters"] == cap for p in b),
            gap_max=float(gap.max()),
            gap_p95=float(np.percentile(gap, 95)),
            gap_fail=sum("dynamics_gap" in p["failures"] for p in b),
            friction_fail=sum("friction" in p["failures"] for p in b),
            min_margin_N=min(r["margin_N"] for r in a),
            peak_mm=max(r["tcp_mm"] for r in a),
            force_breaches=sum(r["first_force_s"] is not None for r in a),
        )
        for k in ("solver_ms", "total_ms"):
            v = np.array([p[k] for p in b])
            stats[k] = dict(
                mean=float(v.mean()),
                median=float(np.median(v)),
                p95=float(np.percentile(v, 95)),
                maximum=float(v.max()),
                over250=int(sum(v > 250)),
            )
        out[str(cap)] = stats
    return out


def build(src, dest):
    cfg = plan()
    if read(src / "config.json") != cfg or read(dest / "config.json") != cfg:
        raise ValueError("plan mismatch")
    with (OLD / "episodes.csv").open() as f:
        base = {r["name"]: r for r in csv.DictReader(f) if r["arm"] == "scaled"}
    rows = []
    req = []
    for c in cfg["jobs"]:
        n = c["name"]
        folder = src / n
        if read(folder / "model.json") != c["expected"]:
            raise ValueError(n)
        with np.load(folder / "limits.npz") as limits:
            with np.load(
                folder / f"BC_{c['actions']['scaled'][0]}_shift_50.npz"
            ) as high:
                guidance = high["guidance"]
            for cap in CAPS:
                stem = folder / f"BC_{c['actions']['scaled'][0]}_shift_{cap}"
                with np.load(str(stem) + ".npz") as z:
                    row, plans = audit(
                        c, cap, read(Path(str(stem) + ".json")), dict(z), limits
                    )
                    if cap == 5:
                        q0 = z["q"][0]
                        times = [p["t"] for p in plans]
                        for k in (
                            "ok",
                            "tcp_mm",
                            "accepted",
                            "margin_N",
                            "converged",
                            "J3_headroom",
                        ):
                            np.testing.assert_allclose(
                                row[k], float(base[n][k]), rtol=0, atol=1e-6
                            )
                    np.testing.assert_array_equal(q0, z["q"][0])
                    mask = z["applied"] < (row["first_reject_s"] or np.inf)
                    np.testing.assert_allclose(
                        z["guidance"][mask], guidance[mask], atol=1e-10, rtol=0
                    )
                    np.testing.assert_array_equal(times, [p["t"] for p in plans])
                rows.append(row)
                req.extend(plans)
    stats = summarize(rows, req)
    write(dest / "episodes.csv", rows)
    write(dest / "requests.csv", req)
    (dest / "summary.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
    print(stats)


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
