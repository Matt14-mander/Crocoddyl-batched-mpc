"""Independent recomputation from closed-loop records, no native solver needed."""

from pathlib import Path
import json, sys
import numpy as np
from go2_z1_b92f2b_analysis import (
    OLD,
    HERE,
    read,
    sha,
    write,
    force_metrics,
    timing,
    verify,
    audit as old_audit,
)

B = OLD.with_name("go2_z1_b92f2b_2026-12-18")
ARMS = [("oracle", 50)] + [
    (m, k)
    for k in (5, 10)
    for m in (
        "shift",
        "teacher",
        "teacher_only",
        "teacher_keep",
        "shift_only",
        "shift_keep",
    )
]


def check_call(mode, index, log, v, e, accepted):
    seq = index + 1
    if not (
        log["seq"] == v["seq"] == e["sequence"] == seq
        and v["t"] == index * 0.5
        and abs(e["completed_at"] - v["t"] - 0.25) < 1e-8
    ):
        raise ValueError("schedule")
    expected = (
        "teacher"
        if mode.startswith("teacher")
        else ("shift" if v["cut"] is not None else "cold")
    )
    if log["source"] != expected or (
        expected == "cold" or bool(log["projection_error"])
    ) != (log["seed"] is None):
        raise ValueError("seed")
    if expected == "shift" and (
        log["cached"] not in accepted or seq - log["cached"] not in (1, 2)
    ):
        raise ValueError("stale or unacknowledged cache")
    raw, seed = log["raw"], log["seed"]
    keep = bool(
        mode.endswith("_keep") and not log["raw_usable"] and seed and seed["valid"]
    )
    chosen = seed if keep else raw
    if (
        keep != log["retained"]
        or bool(chosen["valid"]) != v["valid"]
        or chosen["gap"] != v["gap"]
        or chosen["failures"] != "|".join(v["failures"])
    ):
        raise ValueError("selection")
    if chosen["valid"] and (
        not chosen["feasible"]
        or chosen["failures"]
        or chosen["margin_N"] < -1e-6
        or chosen["gap"] > 1e-6
        or max(chosen["residual"], chosen["contact"]) > 1e-7
        or chosen["tcp_mm"] > 5
    ):
        raise ValueError("invalid candidate")
    if e["accepted"]:
        d = e["diagnostics"]
        if (
            not v["valid"]
            or max(d["initial_state_error"], d["torque_memory_error"]) > 1e-9
        ):
            raise ValueError("delivery")
        accepted.add(seq)
    return dict(
        projection_error=log["projection_error"],
        source=expected,
        seed_ok=int(seed["valid"]) if seed else None,
        raw_ok=int(log["raw_usable"]),
        retained=int(keep),
        raw_gap=raw["gap"],
        raw_failures=raw["failures"],
        prepare_ms=log["prepare_ms"],
        seed_margin=seed["margin_N"] if seed else None,
        raw_margin=raw["margin_N"],
    )


def audit(c, root, mode, cap):
    name = c["name"]
    if mode in ("oracle", "shift", "teacher"):
        row, requests = old_audit(c, B / name, mode, cap)
        for r in requests:
            r.update(
                projection_error="",
                source="F2-B",
                seed_ok=None,
                raw_ok=None,
                retained=0,
                raw_gap=r["gap"],
                raw_failures=r["failures"],
                prepare_ms=None,
                seed_margin=None,
                raw_margin=None,
            )
        return row, requests
    folder = root / name / mode
    stem = folder / f"BC_{c['actions']['scaled'][0]}_shift_{cap}"
    log = read(folder / f"audit_{cap}.json")
    for ext in ("json", "npz"):
        if sha(stem.with_suffix("." + ext)) != log["files"][ext]:
            raise ValueError("digest")
    r = read(stem.with_suffix(".json"))
    if (r["method"], r["init"], r["cap"]) != ("BC", "shift", cap) or [
        r["mm"],
        r.get("lateral_mm", 0),
        r["height_mm"],
        r["pitch_deg"],
        r["roll_deg"],
    ] != c["actions"]["scaled"]:
        raise ValueError("action")
    with (
        np.load(stem.with_suffix(".npz")) as a,
        np.load(OLD / name / "limits.npz") as limits,
        np.load(OLD / name / f"{stem.name}.npz") as old,
    ):
        z = dict(a)
        j3 = float(limits["limits"][2] - abs(z["tau"][:, -4]).max())
        np.testing.assert_array_equal(z["q"][0], old["q"][0])
    np.testing.assert_allclose(z["target"], np.array(c["expected"]["target"])[:3, 3])
    foot = force_metrics(z["forces"], z["t"])
    peak = 1000 * r["original_task_tcp_peak_m"]
    hold = float(np.linalg.norm(z["hold_tcp"] - z["target"], axis=1).max() * 1000)
    np.testing.assert_allclose(hold, r["hold_error_mm"])
    ok = bool(r["passed"] and z["t"][-1] >= 10.4999 and peak <= 5 and hold <= 5)
    if ok != r["complete"] or not all(
        len(q) == 16 for q in [log["calls"], r["plans"], r["deliveries"]]
    ):
        raise ValueError("episode")
    key = dict(name=name, dy=c["dy"], mode=mode, cap=cap)
    req = []
    accepted = set()
    for i, (v, e, a) in enumerate(zip(r["plans"], r["deliveries"], log["calls"])):
        extra = check_call(mode, i, a, v, e, accepted)
        if (
            not 1 <= v["iters"] <= cap
            or not np.isfinite([v["gap"], v["total_ms"], v["solver_ms"]]).all()
        ):
            raise ValueError("solver")
        req.append(
            dict(
                **key,
                seq=i + 1,
                t=v["t"],
                q_delta_inf=None,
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
                **extra,
            )
        )
    if len(accepted) != r["accepted"]:
        raise ValueError("count")
    return (
        dict(
            **key,
            ok=int(ok),
            strict=int(ok and min(j3, foot["margin_N"]) >= 3),
            tcp_mm=peak,
            rmse_mm=1000 * r["original_task_tcp_rmse_m"],
            hold_mm=hold,
            J3_headroom=j3,
            accepted=len(accepted),
            gap_max=max(q["gap"] for q in req),
            **foot,
            **timing(r, z),
        ),
        req,
    )


def build(root):
    lock = read(root / "lock.json")
    if (
        sha(OLD / "config.json") != lock["source"]
        or sha(B / "lock.json") != lock["bank"]
    ):
        raise ValueError("lock")
    for f, h in lock["scripts"].items():
        if sha(HERE / f) != h:
            raise ValueError(f)
    jobs = read(OLD / "config.json")["jobs"]
    for c in jobs:
        verify(B / c["name"], read(B / "lock.json")["teachers"][c["name"]])
    rows = []
    requests = []
    summary = {}
    for mode, cap in ARMS:
        group = []
        req = []
        for c in jobs:
            row, items = audit(c, root, mode, cap)
            group.append(row)
            req.extend(items)
        if len(group) != 5 or len(req) != 80:
            raise ValueError("incomplete grid")
        rows.extend(group)
        requests.extend(req)
        stats = dict(
            projection_fallback=sum(bool(v["projection_error"]) for v in req),
            completed=sum(r["ok"] for r in group),
            strict=sum(r["strict"] for r in group),
            accepted=sum(v["accepted"] for v in req),
            retained=sum(v["retained"] for v in req),
            retained_accepted=sum(v["retained"] * v["accepted"] for v in req),
            peak_mm=max(r["tcp_mm"] for r in group),
            hold_mm=max(r["hold_mm"] for r in group),
            margin_N=min(r["margin_N"] for r in group),
            j3_Nm=min(r["J3_headroom"] for r in group),
            gap_fail=sum(v["gap"] > 1e-6 for v in req),
            raw_gap_fail=sum(v["raw_gap"] > 1e-6 for v in req),
            friction_fail=sum("friction" in v["failures"] for v in req),
        )
        for k in ("solver_ms", "total_ms"):
            t = np.array([v[k] for v in req])
            stats[k] = dict(
                mean=float(t.mean()),
                p95=float(np.percentile(t, 95)),
                over250=int(sum(t > 250)),
            )
        summary[f"{mode}_{cap}"] = stats
    return rows, requests, summary


if __name__ == "__main__":
    root = Path(sys.argv[1])
    rows, requests, stats = build(root)
    write(root / "episodes.csv", rows)
    write(root / "requests.csv", requests)
    (root / "summary.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
    for k, s in stats.items():
        print(
            k, s["completed"], s["accepted"], s["retained"], s["peak_mm"], s["margin_N"]
        )
