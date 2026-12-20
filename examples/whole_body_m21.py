"""Fixed-latency G4 shift, with a separate initial and rolling budget."""

import json
import multiprocessing as mp
import sys
from dataclasses import replace
from itertools import product
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
from whole_body_m20 import NAMES, ROOT, base


def design(root):
    jobs = json.loads((ROOT / "go2_z1_b92f2h1_2026-12-18/config.json").read_text())["jobs"]
    for period in (500, 200, 100, 50):
        for name, (boot, k) in product(NAMES, [(5, 1), (5, 2), (5, 3), (1, 1)]):
            c = next(r for r in jobs if r["name"] == name)
            yield c, period, boot, k, 10, 19, root / name / f"p{period}_b{boot}_k{k}"
    for name, (boot, k) in product(NAMES, [(5, 1), (1, 1), (3, 3)]):
        c = next(r for r in jobs if r["name"] == name)
        yield c, 500, boot, k, 20, 250, root / name / f"anchor_b{boot}_k{k}"


def delayed(root):
    for c, period, b, k, control, _, out in design(root):
        if (period, b, k) == (200, 5, 1):
            for latency in (99, 189):
                yield c, period, b, k, control, latency, out.with_name(f"lag_{latency}")


def run(task):
    import go2_z1_b92f2e_capture as capture
    import go2_z1_b92f2g_window as window
    from go2_z1_b81_analysis import force_metrics

    from crocoddyl_batched_mpc.controllers import async_cpu
    from crocoddyl_batched_mpc.controllers import async_whole_body as backend
    from crocoddyl_batched_mpc.planners.persistent_whole_body import PersistentWholeBodyPlanner

    c, period, boot, k, control, delay, out = task
    out.mkdir(parents=True, exist_ok=True)
    if (out / "result.json").exists():
        return
    orig = capture.p.ScheduledWWorker
    episode = capture.p.run_async_cpu_episode
    events = []
    inputs = []
    targets = base.schedule("phased")
    limits = {}

    def sim(robot, *args, **kw):
        limits["tau"] = robot.torque_limits
        kw["settings"] = replace(kw["settings"], replan_period=period / 1000 - 1e-9)
        kw["wall_settings"] = async_cpu.WallCPUSettings(control_period=control / 1000)
        return episode(robot, *args, **kw)

    def factory(*args, **kw):
        kw["latency"] = delay / 1000
        if control == 10:
            kw["execution"].costs["after_solve"] = 0.003
        worker = orig(*args, **kw)
        pl = worker.engine.planner
        solve = pl.solve
        submit = worker.submit
        stamp = None

        def send(req):
            nonlocal stamp
            stamp = req.snapshot.time
            inputs.append(
                np.r_[
                    stamp,
                    req.snapshot.state,
                    req.snapshot.previous_torque,
                    targets[min(15, int((stamp + 1e-8) / 0.5))],
                ]
            )
            return submit(req)

        def decide(ref, prev, **opts):
            i = len(events)
            cap = boot if i == 0 else k
            ref = base.env.adjust(
                ref, stamp, np.array(targets[min(15, int((stamp + 1e-8) / 0.5))]), capture.driver
            )
            t = perf_counter()
            plan, log = window.decide(
                pl,
                lambda *a, **kw: solve(*a, iteration_budget=cap, **kw),
                "G4",
                None,
                ref,
                prev,
                **opts,
            )
            events.append(
                dict(
                    t=stamp,
                    cap=cap,
                    iters=log["iterations"],
                    raw=log["raw_ok"],
                    repair=log["repaired"],
                    ms=1000 * (perf_counter() - t),
                )
            )
            if pl.solver_builds != 1:
                raise ValueError("cache")
            return plan

        pl.solve = decide
        worker.submit = send
        return worker

    with (
        patch.object(backend, "CachedWholeBodyPlanner", PersistentWholeBodyPlanner),
        patch.object(capture.p, "run_async_cpu_episode", sim),
    ):
        capture.play(c, max(boot, k), out, factory)
    stem = next(out.glob("BC*.json"))
    log = json.loads(stem.read_text())
    if len(events) != len(log["plans"]) or not events or len(events) != log["requests"]:
        raise ValueError((out, len(events), log["requests"], log["deliveries"][:1]))
    np.testing.assert_allclose(
        [e["t"] for e in events], np.arange(len(events)) * period / 1000, atol=1e-7
    )
    with np.load(stem.with_suffix(".npz")) as z:
        margin = force_metrics(z["forces"], z["t"])["margin_N"]
        j3 = float(limits["tau"][-4] - abs(z["tau"][:, -4]).max())
    row = dict(
        name=c["name"],
        period=period,
        boot=boot,
        k=k,
        control=control,
        latency=delay,
        ok=log["complete"],
        strict=bool(log["complete"] and min(j3, margin) >= 3),
        margin=margin,
        j3=j3,
        tcp=1000 * log["original_task_tcp_peak_m"],
        accepted=log["accepted"],
        requests=len(events),
        abort=bool(log["termination"]),
        events=events,
    )
    (out / "result.json").write_text(json.dumps(row, allow_nan=False))
    np.save(out / "inputs.npy", inputs)
    print(out, log["complete"], len(events), flush=True)


if __name__ == "__main__":
    import torch

    torch.set_num_threads(1)
    jobs = list(design(Path(sys.argv[1])))
    if sys.argv[2] == "lag":
        jobs = list(delayed(Path(sys.argv[1])))
    if sys.argv[2] == "capture":
        jobs = [
            (c, 200, 5, 1, 10, 19, Path(sys.argv[1]) / c["name"])
            for c, period, b, k, _, _, _ in jobs
            if period == 200 and b == 5 and k == 1
        ]
        jobs = jobs[:3]
    if sys.argv[2] == "pilot":
        jobs = [jobs[i] for i in (0, 12, 24, 36, 37, 38, -1)]
    if sys.argv[2] not in ("all", "capture", "pilot", "lag"):
        raise ValueError("mode")
    with mp.get_context("fork").Pool(min(len(jobs), 7)) as pool:
        pool.map(run, jobs, chunksize=1)
