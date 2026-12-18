"""Independent recomputation from closed-loop records, no native solver needed."""

from pathlib import Path
import json, sys
import numpy as np
from go2_z1_b92f2b_analysis import OLD, HERE, read, sha, write, force_metrics, timing

MODES = ["G0", "G1", "G2", "G3", "G4"]
ARMS = [(m, k) for k in (5, 10) for m in MODES]


def paired(root):
    stem = (
        "go2_z1_b92f2g_window"
        if read(root / "methods.json")["script"]
        == sha(HERE / "go2_z1_b92f2g_window.py")
        else "go2_z1_b92f2g"
    )
    src = read(root / "source.json")
    methods = read(root / "methods.json")
    loop = read(root / "loop.json")
    for f, h in src["scripts"].items():
        if sha(HERE / f) != h:
            raise ValueError(f)
    if (
        sha(OLD / "config.json") != src["config"]
        or methods
        != dict(
            script=sha(HERE / (stem + ".py")),
            source=sha(root / "source.json"),
            snapshots=sha(root / "snapshots.json"),
        )
        or loop
        != dict(
            script=sha(HERE / (stem + "_loop.py")),
            methods=sha(root / "methods.json"),
            paired=sha(root / "paired.json"),
            workers=3,
        )
    ):
        raise ValueError("version")
    rows = []
    for name, digest in read(root / "paired.json").items():
        file = root / name
        if (
            sha(file) != read(root / "snapshots.json")[name]
            or sha(file.with_suffix(".json")) != digest
        ):
            raise ValueError(name)
        with np.load(file) as z:
            if (
                z["time"] != (z["seq"] - 1) * 0.5
                or z["cut"] != 14
                or not all(np.isfinite(z[k]).all() for k in z)
            ):
                raise ValueError("snapshot")
            seq = int(z["seq"])
        for a in read(file.with_suffix(".json")):
            if a["seq"] != seq or (a["mode"] == "G0" and a["final"]["valid"]):
                raise ValueError("reproduction")
            row = {
                k: a[k]
                for k in (
                    "history",
                    "mode",
                    "dy",
                    "cap",
                    "seq",
                    "selected",
                    "adjusted",
                    "qp_failed",
                    "retained",
                    "iterations",
                    "error",
                )
            }
            row.update(
                repaired=a["repaired"],
                post_margin=a["post"]["margin_N"] if a["post"] else None,
                post_ok=a["post"]["valid"] if a["post"] else None,
                scale=a.get("tail_scale"),
                accel_delta=a["accel_delta"],
                tcp_delta_mm=a["tcp_delta_mm"],
            )
            for stage in ("seed", "raw", "final"):
                row.update({stage + "_" + k: v for k, v in a[stage].items()})
            rows.append(row)
    if (
        len(rows) != 45
        or len({(r["history"], r["mode"], r["dy"], r["cap"]) for r in rows}) != 45
    ):
        raise ValueError("pairs")
    return rows


def check_call(mode, index, log, v, e, accepted):
    seq = index + 1
    if not (
        log["seq"] == v["seq"] == e["sequence"] == seq
        and v["t"] == index * 0.5
        and abs(e["completed_at"] - v["t"] - 0.25) < 1e-8
    ):
        raise ValueError("schedule")
    expected = "shift" if v["cut"] is not None else "cold"
    allowed = (
        {"cold"} if expected == "cold" else ({"shift"} if log["error"] else {mode})
    )
    if log["selected"] not in allowed or log["cut"] != v["cut"]:
        raise ValueError("source")
    if expected == "shift" and (
        log["cached"] not in accepted or seq - log["cached"] not in (1, 2)
    ):
        raise ValueError("stale or unacknowledged cache")
    raw, seed = log["raw"], log["seed"]
    post = log["post"]
    attempted = bool(
        mode in ("G1", "G4") and not log["raw_ok"] and "friction" in raw["failures"]
    )
    if attempted != (post is not None):
        raise ValueError("repair trigger")
    repaired = bool(post and post["valid"])
    if repaired != log["repaired"] or (
        post and (log["tcp_delta_mm"] > 1e-8 or log["accel_delta"] > 1e-7)
    ):
        raise ValueError("postcheck")
    keep = bool(not repaired and not log["raw_ok"] and seed and seed["valid"])
    chosen = post if repaired else seed if keep else raw
    if (
        chosen != log["final"]
        or keep != log["retained"]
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
        post_attempt=int(attempted),
        repaired=int(repaired),
        scale=log.get("tail_scale"),
        post_ms=log["post_ms"],
        post_margin=post["margin_N"] if post else None,
        post_failures=post["failures"] if post else "",
        post_failed=log["post_failed"],
        tcp_delta_mm=log["tcp_delta_mm"],
        accel_delta=log["accel_delta"],
        seed_tcp_mm=seed["tcp_mm"] if seed else None,
        seed_failures=seed["failures"] if seed else "",
        seed_feasible=seed["feasible"] if seed else None,
        seed_RL=seed["RL"] if seed else None,
        seed_RR=seed["RR"] if seed else None,
        raw_tcp_mm=raw["tcp_mm"],
        raw_terminal=raw["terminal"],
        prefix_adjusted=log["prefix_adjusted"],
        seed_gap=seed["gap"] if seed else None,
        pre_gap=log["before"]["gap"] if log["before"] else None,
        plan_RL=chosen["RL"],
        plan_RR=chosen["RR"],
        residual=chosen["residual"],
        contact=chosen["contact"],
        projection_error=log["error"],
        selected=log["selected"],
        adjusted=log["adjusted"],
        qp_failed=log["qp_failed"],
        source=expected,
        seed_ok=int(seed["valid"]) if seed else None,
        raw_ok=int(log["raw_ok"]),
        retained=int(keep),
        raw_gap=raw["gap"],
        raw_failures=raw["failures"],
        prepare_ms=log["prepare_ms"],
        seed_margin=seed["margin_N"] if seed else None,
        raw_margin=raw["margin_N"],
    )


def audit(c, root, mode, cap):
    name = c["name"]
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
    jobs = read(OLD / "config.json")["jobs"]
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
            post_attempt=sum(t["post_attempt"] for t in req),
            repaired=sum(t["repaired"] for t in req),
            post_failed=sum(t["post_failed"] for t in req),
            accepted_gap=max(t["gap"] for t in req if t["accepted"]),
            seed_max_gap=max(t["seed_gap"] for t in req if t["seed_gap"] is not None),
            seed_feasible=sum(t["seed_feasible"] or 0 for t in req),
            seed_valid=sum(t["seed_ok"] or 0 for t in req),
            seed_count=sum(t["seed_ok"] is not None for t in req),
            RL=min(r["RL"] for r in group),
            RR=min(r["RR"] for r in group),
            max_gap=max(t["gap"] for t in req),
            max_residual=max(t["residual"] for t in req),
            max_contact=max(t["contact"] for t in req),
            prefix_adjusted=sum(t["prefix_adjusted"] for t in req),
            adjusted=sum(v["adjusted"] for v in req),
            qp_failed=sum(v["qp_failed"] for v in req),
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
    write(root / "snapshot.csv", paired(root))
    rows, requests, stats = build(root)
    write(root / "episodes.csv", rows)
    write(root / "requests.csv", requests)
    first = []
    for r in rows:
        episode = [
            v for v in requests if all(r[k] == v[k] for k in ("name", "cap", "mode"))
        ]
        bad = next((v for v in episode if not v["accepted"]), None)
        if bad:
            first.append(bad)
    if first:
        write(root / "first_rejections.csv", first)
    (root / "summary.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
    for k, s in stats.items():
        print(
            k, s["completed"], s["accepted"], s["retained"], s["peak_mm"], s["margin_N"]
        )
