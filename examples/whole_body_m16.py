"""Native G4 boundary and reference schedule experiment, one process per worker."""

import json
import multiprocessing as mp
import sys
import traceback
from pathlib import Path
from unittest.mock import patch

import numpy as np
from whole_body_m1 import cases, env

FIXED = (-10, 0, 6, -1, 0)
BUDGETS = (1, 2, 3, 5, 10)


def schedule(label):
    prev = np.zeros(5)
    path = []
    for i in range(16):
        if label.startswith("x"):
            target = (float(label[1:]), 0, 0, 0, 0)
        elif label == "fixed":
            target = FIXED
        else:
            target = stage(label, i)
        prev = prev + np.clip(np.array(target) - prev, -env.SCALE / 2, env.SCALE / 2)
        path.append(prev.tolist())
    return path


def stage(label, i):
    peak = (-17.5, 0, 6, -1, 0)
    if label == "deep":
        return peak
    if label == "phased":
        # Start with translation only. Reach full posture before hold, then unload.
        if i < 3:
            return (-10, 0, 0, 0, 0)
        if i < 10:
            return peak
        if i < 13:
            return FIXED
        return (0, 0, 0, 0, 0)
    raise ValueError(label)


def design(mode, names):
    hard = cases()
    if mode == "smoke":
        return [(hard[0], 2, "deep")]
    if mode == "boundary":
        return [(n, 5, "x" + str(x)) for x in (-10, -12.5, -15, -17.5, -20) for n in hard] + [
            (n, 5, "fixed") for n in names
        ]
    if mode == "budget":
        return [
            (n, k, label) for k in BUDGETS for n in hard for label in ("fixed", "deep", "phased")
        ]
    raise ValueError(mode)


def run(task):
    import go2_z1_b92f2g_window_loop as loop
    from go2_z1_b92f2e_capture import driver
    from go2_z1_b92f2h1 import execute

    c, k, label, out = task
    try:
        targets = schedule(label)
        key = dict(name=c["name"], budget=k, label=label, path=targets)
        dest = out / "metrics.json"
        if dest.exists():
            old = json.loads(dest.read_text())
            if any(old[a] != b for a, b in key.items()):
                raise ValueError("mismatched run")
            return True
        original = loop.decide
        seen = []

        def decide(pl, solve, mode, cut, ref, prev, **kw):
            i = len(seen)
            if pl.settings.max_iterations != k:
                raise ValueError("budget")
            seen.append(i)
            return original(
                pl,
                solve,
                mode,
                cut,
                env.adjust(ref, i * 0.5, np.array(targets[i]), driver),
                prev,
                **kw,
            )

        with patch.object(loop, "decide", decide):
            try:
                execute(c, "G4", k, out)
            except FileNotFoundError as err:
                # Frozen H1 final manifest hardcodes audit_5 after writing all traces.
                if k == 5 or Path(err.filename) != out / "audit_5.json":
                    raise
        if len(seen) != 16:
            raise ValueError("schedule")
        result = audit_run(c, k, label, out)
        tmp = out / "metrics.tmp"
        tmp.write_text(json.dumps(result, allow_nan=False))
        tmp.replace(dest)
        return True
    except Exception:
        print(out, traceback.format_exc(), flush=True)
        return False


def audit_run(c, k, label, out):
    import hashlib

    from go2_z1_b81_analysis import force_metrics

    key = dict(name=c["name"], budget=k, label=label, path=schedule(label))
    stem = out / f"BC_{c['actions']['scaled'][0]}_shift_{k}"
    log = json.loads(stem.with_suffix(".json").read_text())
    audit = json.loads((out / f"audit_{k}.json").read_text())
    for ext in ("npz", "json"):
        if (
            hashlib.sha256(stem.with_suffix("." + ext).read_bytes()).hexdigest()
            != audit["files"][ext]
        ):
            raise ValueError("digest")
    calls = audit["calls"]
    plans = log["plans"]
    deliveries = log["deliveries"]
    if log["cap"] != k or len(plans) != 16 or len(calls) != 16:
        raise ValueError("schedule")
    for j, (p, q, e) in enumerate(zip(plans, calls, deliveries, strict=True)):
        if not (
            p["seq"] == q["seq"] == e["sequence"] == j + 1
            and p["t"] == j * 0.5
            and 1 <= q["iterations"] <= k
        ):
            raise ValueError("request")
    with np.load(stem.with_suffix(".npz")) as z, np.load(out / "joints.npz") as lim:
        foot = force_metrics(z["forces"], z["t"])
        tau = lim["torque"] - np.abs(z["tau"]).max(0)
        pos = z["q"][:, 7:]
        slack = np.minimum(pos.min(0) - lim["lo"], lim["hi"] - pos.max(0))
        speed = lim["velocity"] - lim["vmax"]
        key.update(
            foot,
            j3=float(tau[-4]),
            torque=float(tau.min()),
            pos=float(slack.min()),
            speed=float(speed.min()),
        )
    key.update(
        ok=log["complete"],
        strict=bool(log["complete"] and min(key["j3"], key["margin_N"]) >= 3),
        tcp_mm=1000 * log["original_task_tcp_peak_m"],
        rmse=1000 * log["original_task_tcp_rmse_m"],
        failures=log["failures"],
        accepted=log["accepted"],
        iters=sum(q["iterations"] for q in calls),
        cap=sum(q["iterations"] == k for q in calls),
        converged=sum(p["converged"] for p in plans),
        repair=sum(q["repaired"] for q in calls),
        retained=sum(q["retained"] for q in calls),
        rejected=[e["sequence"] for e in deliveries if not e["accepted"]],
        solver_ms=float(np.median([q["solver_ms"] for q in calls])),
    )
    key.update(
        duration=log["integrated_duration_s"],
        hold=log["hold_error_mm"],
        raw_invalid=sum(not q["raw_ok"] for q in calls),
        qp_failed=sum(q["qp_failed"] + q["post_failed"] for q in calls),
    )
    if (
        key["accepted"] != 16 - len(key["rejected"])
        or not np.isfinite([key["tcp_mm"], key["margin_N"], key["j3"]]).all()
    ):
        raise ValueError("metrics")
    return key


def main(root, workers, mode):
    from go2_z1_b92f2h1 import configuration

    jobs = {c["name"]: c for c in configuration()["jobs"]}
    tasks = [(jobs[n], k, label, root / n / f"{label}_{k}") for n, k, label in design(mode, jobs)]
    print("start", len(tasks), flush=True)
    with mp.get_context("fork").Pool(workers) as pool:
        failed = 0
        for i, ok in enumerate(pool.imap_unordered(run, tasks), 1):
            failed += not ok
            if i % 15 == 0 or i == len(tasks):
                print(i, failed, flush=True)
    if failed:
        raise RuntimeError(f"{failed} failed")


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
