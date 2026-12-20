"""Single-worker native Box-FDDP profiling and independent closed-loop comparisons."""

import json
import sys
from contextlib import ExitStack
from itertools import product
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np
import whole_body_m16 as base
from whole_body_m1 import ROOT

METHODS = ("fresh", "g4", "shift", "rollout")
CAPS = (1, 2, 3, 5)
NAMES = ("d270_m3.5_y0", "d255_m3.5_y0", "d270_m3.25_y0")


def design(root, names):
    jobs = json.loads((ROOT / "go2_z1_b92f2h1_2026-12-18/config.json").read_text())["jobs"]
    for name in names:
        c = next(c for c in jobs if c["name"] == name)
        for k, method in product(reversed(CAPS), METHODS):
            yield c, method, k, root / name / f"{method}_{k}"


def run(task):
    import go2_z1_b92f2g_window as window
    import go2_z1_b92f2g_window_loop as loop
    from go2_z1_b92f2e_capture import driver
    from go2_z1_b92f2h1 import execute

    from crocoddyl_batched_mpc.controllers import async_cpu
    from crocoddyl_batched_mpc.controllers import async_whole_body as backend
    from crocoddyl_batched_mpc.planners.persistent_whole_body import PersistentWholeBodyPlanner

    c, method, k, out = task
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "profile.json"
    if dest.exists():
        return
    targets = base.schedule("phased")
    original = loop.decide
    events = []
    phases = {}

    def measure(stack, owner, attr, label):
        old = getattr(owner, attr)

        def timed(*args, **kw):
            t = perf_counter()
            try:
                return old(*args, **kw)
            finally:
                phases[label] = phases.get(label, 0.0) + (perf_counter() - t) * 1000

        stack.enter_context(patch.object(owner, attr, timed))

    def decide(pl, solve, mode, cut, ref, prev, **kw):
        t = perf_counter()
        ref = base.env.adjust(ref, len(events) * 0.5, np.array(targets[len(events)]), driver)
        shifted = cut is not None and cut > 0
        if method in ("shift", "rollout"):
            if shifted and method == "rollout":
                pr = pl.build_problem(ref, prev, initial_state=kw["initial_state"])
                kw["initial_guess"] = window.project(pl, pr, *kw["initial_guess"], True)
            cut = None
        warm = perf_counter()
        plan, log = original(pl, solve, mode, cut, ref, prev, **kw)
        elapsed = 1000 * (perf_counter() - t)
        diag = plan.diagnostics
        event = dict(
            seq=len(events) + 1,
            shifted=bool(shifted),
            iters=log["iterations"],
            total=elapsed,
            prepare=(warm - t) * 1000 + log["prepare_ms"],
            solver=log["solver_ms"],
            post=log["post_ms"],
            repair=log["repaired"],
            retained=log["retained"],
            raw_ok=log["raw_ok"],
            problem_builds=getattr(pl, "problem_builds", None),
            solver_builds=getattr(pl, "solver_builds", None),
        )
        for key in ("problem_construct", "solver_setup", "seed_prepare", "validation"):
            val = diag.get(key + "_time_s")
            event[key] = None if val is None else 1000 * val
        events.append(event)
        return plan, log

    with ExitStack() as stack:
        if method != "fresh":
            stack.enter_context(
                patch.object(backend, "CachedWholeBodyPlanner", PersistentWholeBodyPlanner)
            )
        stack.enter_context(patch.object(loop, "decide", decide))
        for owner, attr, label in [
            (backend.WWorkerEngine, "solve", "engine"),
            (async_cpu.WholeBodyQP, "solve", "wbc"),
            (async_cpu.AsyncCPUPlant, "step", "plant"),
            (window, "correct", "correct"),
            (window, "tracking_tail", "tail"),
            (window, "project", "projection"),
            (window, "evaluate", "evaluate"),
        ]:
            measure(stack, owner, attr, label)
        start = perf_counter()
        cpu = process_time()
        stem = out / f"BC_{c['actions']['scaled'][0]}_shift_{k}"
        try:
            execute(c, "G4", k, out)
        except FileNotFoundError as e:
            if k == 5 or Path(e.filename) != out / "audit_5.json":
                raise
        wall = perf_counter() - start
        cpu = process_time() - cpu
    log = json.loads(stem.with_suffix(".json").read_text())
    base.audit_run(c, k, "phased", out)
    if len(events) != 16 or any(not 1 <= r["iters"] <= k for r in events):
        raise ValueError("invalid budget")
    if method != "fresh" and (events[-1]["problem_builds"], events[-1]["solver_builds"]) != (1, 1):
        raise ValueError("persistent workspace not used")
    data = dict(
        events=events, phases=phases, wall=wall, cpu=cpu, method=method, k=k, name=c["name"]
    )
    dest.write_text(json.dumps(data, allow_nan=False))
    print(method, k, len(events), log["complete"], round(wall, 2), flush=True)


if __name__ == "__main__":
    import multiprocessing as mp

    import torch

    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    if sys.argv[2] == "serial":
        for task in design(root, NAMES[:1]):
            run(task)
    elif sys.argv[2] == "repeat":
        for rep in (1, 2):
            cases = [
                task
                for task in design(root / f"repeat{rep}", NAMES[:1])
                if (task[1], task[2]) in {("fresh", 5), ("g4", 5), ("g4", 2), ("shift", 3)}
            ]
            for task in cases[::-1] if rep == 1 else cases[1:] + cases[:1]:
                run(task)
    elif sys.argv[2] == "stress":
        with mp.get_context("fork").Pool(6) as pool:
            pool.map(run, list(design(root, NAMES[1:])), chunksize=1)
    else:
        raise ValueError("serial, repeat or stress")
