"""Alternating matched-input native solver timing, separate from episode timings."""

import json
import sys
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np


def replay(dest):
    import crocoddyl
    import pinocchio
    import torch
    from go2_z1_b92f2e_capture import driver, p

    from crocoddyl_batched_mpc.planners.cached_whole_body import CachedWholeBodyPlanner
    from crocoddyl_batched_mpc.planners.persistent_whole_body import PersistentWholeBodyPlanner
    from crocoddyl_batched_mpc.planners.standing_whole_body import smooth_tcp_reference

    torch.set_num_threads(1)
    with driver.loaded.payload(3.5, (0.0, 0.0, 0)):
        robot = p.load_go2_arm()
    task = driver.loaded.reach(robot, 0.270)
    x = task.nominal_states[0].copy()
    ref = [smooth_tcp_reference(robot, p.PS, (d, 0.0, 0.0), q=x[:25]) for d in (0.005, 0.015)]
    settings = replace(p.PS, max_iterations=1)
    fresh = CachedWholeBodyPlanner(robot, settings, x)
    kept = PersistentWholeBodyPlanner.rti(robot, p.PS, x)
    first = fresh.solve(ref[0])
    seed = (first.mpc.xs[0].numpy().copy(), first.mpc.us[0].numpy().copy())
    rows = []
    for i in range(22):
        prev = seed[1][0] + 0.01 * (i % 3)
        state = x.copy()
        state[25] += 0.0001 * (i % 5)
        seed[0][0] = state
        plans = []
        for pl in (fresh, kept) if i % 2 else (kept, fresh):
            t = perf_counter()
            plan = pl.solve(ref[(i // 2) % 2], prev, initial_guess=seed, initial_state=state)
            total = (perf_counter() - t) * 1000
            assert plan.mpc.iterations.item() == 1
            plans.append(plan)
            if i >= 2:
                rows.append(
                    dict(
                        pair=i - 2,
                        backend="fresh" if pl is fresh else "persistent",
                        total=total,
                        construct=plan.diagnostics["problem_construct_time_s"] * 1000,
                        setup=plan.diagnostics["solver_setup_time_s"] * 1000,
                        solver=plan.solve_time_s * 1000,
                    )
                )
        for attr in ("xs", "us"):
            a, b = [getattr(r.mpc, attr).numpy() for r in plans]
            assert np.isfinite(a).all()
            np.testing.assert_allclose(a, b, atol=1e-9, rtol=0)
        np.testing.assert_allclose(plans[0].forces_world, plans[1].forces_world, atol=1e-9, rtol=0)
    assert (kept.problem_builds, kept.solver_builds) == (1, 1)
    kept.settings = replace(settings, max_iterations=2)
    kept.solve(ref[0])
    assert (kept.problem_builds, kept.solver_builds) == (2, 2)
    inertia = robot.model.inertias[1]
    inertia.mass += 0.01
    try:
        kept.build_problem(ref[0])
    except ValueError as exc:
        assert "payload changed" in str(exc)
    else:
        raise AssertionError("stale model")
    data = dict(crocoddyl=crocoddyl.__version__, pinocchio=pinocchio.__version__, rows=rows)
    dest.write_text(json.dumps(data, allow_nan=False))
    for name in ("fresh", "persistent"):
        print(
            name,
            np.median(
                [
                    [r[k] for k in ("total", "construct", "setup", "solver")]
                    for r in rows
                    if r["backend"] == name
                ],
                axis=0,
            ),
        )


if __name__ == "__main__":
    replay(Path(sys.argv[1]))
