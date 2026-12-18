"""Warm-start replay audit. Raw driver init identifies the tail operation only."""

import json, sys
from pathlib import Path
import numpy as np
from phase_b92f2a import plan
from phase_b92e import HERE, sha, read, write
from go2_z1_b81_analysis import force_metrics
from go2_z1_b85_timing import timing

OLD = HERE.parent / "docs/benchmarks/go2_z1_b92f2a_2026-12-17"
ARMS = [("oracle", 50)] + [
    (m, k) for k in (5, 10) for m in ("shift", "nominal", "consistent", "teacher")
]


def verify(folder, digest):
    file = folder / "teacher.npz"
    if sha(file) != digest:
        raise ValueError("teacher digest")
    with np.load(file) as a:
        np.testing.assert_array_equal(a["t"], np.arange(16) * 0.5)
        for k, shape in (("xs", (16, 25, 49)), ("us", (16, 24, 18))):
            if a[k].shape != shape or not np.isfinite(a[k]).all():
                raise ValueError(k)


def audit(c, folder, mode, cap):
    n = c["name"]
    init = "shift" if mode in ("oracle", "teacher") else mode
    stem = f"BC_{c['actions']['scaled'][0]}_{init}_{cap}"
    r = read(folder / mode / (stem + ".json"))
    if (r["method"], r["init"], r["cap"]) != ("BC", init, cap) or [
        r["mm"],
        r.get("lateral_mm", 0),
        r["height_mm"],
        r["pitch_deg"],
        r["roll_deg"],
    ] != c["actions"]["scaled"]:
        raise ValueError("intervention")
    with (
        np.load(folder / mode / (stem + ".npz")) as data,
        np.load(OLD / n / "limits.npz") as limits,
    ):
        z = dict(data)
        j3 = float(limits["limits"][2] - np.abs(z["tau"][:, -4]).max())
    with np.load(OLD / n / f"BC_{c['actions']['scaled'][0]}_shift_{cap}.npz") as prev:
        np.testing.assert_array_equal(z["q"][0], prev["q"][0])
        if mode in ("oracle", "shift"):
            for k in ("q", "tau", "forces", "guidance", "t"):
                np.testing.assert_allclose(z[k], prev[k], rtol=0, atol=1e-9)
    np.testing.assert_allclose(z["target"], np.array(c["expected"]["target"])[:3, 3])
    foot = force_metrics(z["forces"], z["t"])
    peak = r["original_task_tcp_peak_m"] * 1000
    ok = bool(
        r["passed"]
        and z["t"][-1] >= 10.4999
        and peak <= 5
        and r["hold_error_mm"] is not None
        and r["hold_error_mm"] <= 5
    )
    if ok != r["complete"]:
        raise ValueError("completion")
    events = {e["sequence"]: e for e in r["deliveries"]}
    if len(events) != 16 or [p["seq"] for p in r["plans"]] != list(range(1, 17)):
        raise ValueError("schedule")
    key = dict(name=n, dy=c["dy"], mode=mode, cap=cap)
    with np.load(folder / "teacher.npz") as bank:
        ids = np.searchsorted(z["t"], bank["t"] - 1e-8)
        np.testing.assert_allclose(z["t"][ids], bank["t"], rtol=0, atol=1e-8)
        delta = np.max(np.abs(z["q"][ids] - bank["xs"][:, 0, :25]), axis=1)
        if mode == "oracle":
            np.testing.assert_allclose(delta, 0, atol=1e-8)
    req = []
    for v in r["plans"]:
        e = events[v["seq"]]
        np.testing.assert_allclose(e["completed_at"] - v["t"], 0.25)
        if (
            v["t"] != (v["seq"] - 1) * 0.5
            or not 1 <= v["iters"] <= cap
            or not np.isfinite([v["gap"], v["solver_ms"], v["total_ms"]]).all()
        ):
            raise ValueError("solve")
        req.append(
            dict(
                **key,
                seq=v["seq"],
                t=v["t"],
                q_delta_inf=float(delta[v["seq"] - 1]),
                cut=v["cut"],
                iters=v["iters"],
                gap=v["gap"],
                accepted=int(e["accepted"]),
                converged=int(v["converged"]),
                solver_ms=v["solver_ms"],
                fill_ms=v["fill_ms"],
                total_ms=v["total_ms"],
                friction=v["violations"]["friction"],
                failures="|".join(v["failures"]),
            )
        )
    if sum(p["accepted"] for p in req) != r["accepted"]:
        raise ValueError("acceptance")
    return (
        dict(
            **key,
            ok=int(ok),
            strict=int(ok and min(j3, foot["margin_N"]) >= 3),
            tcp_mm=peak,
            rmse_mm=1000 * r["original_task_tcp_rmse_m"],
            hold_mm=r["hold_error_mm"],
            J3_headroom=j3,
            accepted=r["accepted"],
            gap_max=max(p["gap"] for p in req),
            **foot,
            **timing(r, z),
        ),
        req,
    )


def summarize(rows, requests):
    out = {}
    for mode, cap in ARMS:
        a = [r for r in rows if (r["mode"], r["cap"]) == (mode, cap)]
        b = [r for r in requests if (r["mode"], r["cap"]) == (mode, cap)]
        if len(a) != 5 or len(b) != 80 or len({r["name"] for r in a}) != 5:
            raise ValueError("incomplete")
        q = dict(
            dy=[r["dy"] for r in a if r["ok"]],
            strict=sum(r["strict"] for r in a),
            accepted=sum(p["accepted"] for p in b),
            converged=sum(p["converged"] for p in b),
            iterations=sum(p["iters"] for p in b),
            gap_max=max(p["gap"] for p in b),
            gap_fail=sum("dynamics_gap" in p["failures"] for p in b),
            friction_fail=sum("friction" in p["failures"] for p in b),
            breaches=sum(r["first_force_s"] is not None for r in a),
            min_margin_N=min(r["margin_N"] for r in a),
            peak_mm=max(r["tcp_mm"] for r in a),
        )
        for k in ("solver_ms", "total_ms"):
            t = np.array([p[k] for p in b])
            q[k] = dict(
                mean=float(t.mean()),
                p95=float(np.percentile(t, 95)),
                maximum=float(t.max()),
                over250=int(sum(t > 250)),
            )
        out[f"{mode}_{cap}"] = q
    return out


def build(src, dest):
    cfg = plan()
    lock = read(src / "lock.json")
    if (
        lock["script"] != sha(HERE / "go2_z1_b92f2b.py")
        or lock["source"] != sha(OLD / "config.json")
        or cfg != read(OLD / "config.json")
    ):
        raise ValueError("lock")
    rows = []
    requests = []
    for c in cfg["jobs"]:
        n = c["name"]
        verify(src / n, lock["teachers"][n])
        if sorted(map(tuple, lock["orders"][n])) != sorted(ARMS[1:]):
            raise ValueError("arms")
        for mode, cap in ARMS:
            row, req = audit(c, src / n, mode, cap)
            rows.append(row)
            requests.extend(req)
    stats = summarize(rows, requests)
    write(dest / "episodes.csv", rows)
    write(dest / "requests.csv", requests)
    (dest / "summary.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
    for k, r in stats.items():
        print(
            k, r["dy"], r["accepted"], r["min_margin_N"], r["gap_max"], r["solver_ms"]
        )


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
