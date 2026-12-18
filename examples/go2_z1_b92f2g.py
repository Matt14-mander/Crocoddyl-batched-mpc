"""F2-G paired comparison, same feedback trajectory and one Box-FDDP budget."""

from pathlib import Path
import sys, json, time
import numpy as np
from dataclasses import fields, replace
from go2_z1_b92f2g_capture import (
    OLD,
    HERE,
    p,
    read,
    sha,
    setup,
    workers,
    lock,
    source,
    jobs,
)
from go2_z1_b92f2e import (
    driver,
    robot_task,
    redistribute,
    project,
    evaluate,
    retain,
    StandingReference,
    StandingWholeBodyPlanner,
)
from go2_z1_b92f2d import metrics as base_metrics

MODES = ["G0", "G1", "G2", "G3", "G4"]


def metrics(d, f):
    m = p.PS.friction * f[:, :, 2] - abs(f[:, :, :2]).sum(2)
    return dict(
        **base_metrics(d, f),
        RL=float(m[:, 2].min()),
        RR=float(m[:, 3].min()),
        terminal=float(m[-1].min()),
    )


from go2_z1_b92f2f import correct


def tracking_tail(pl, pr, ref, pair, cut, joint, log):
    """One damped TCP correction per uncovered transition, using constrained dynamics."""
    import pinocchio as pin

    x, u = pair
    dt = pl.settings.dt
    I = np.eye(6)
    for j in range(cut, len(u)):
        s = pl._native_state(x[j])
        t = pl._native_control(u[j])
        n = pl._independent_node(s, t)
        J = n["jacobian"]
        K = np.block([[n["mass"], -J.T], [J, np.zeros((12, 12))]])
        da = np.linalg.solve(K, np.eye(36)[:, 6:24])[:24]

        def step(tau):
            data = pr.runningDatas[j]
            pr.runningModels[j].calc(data, np.r_[s, pl._native_control(u[j - 1])], tau)
            return pl._canonical_state(data.xnext)

        pred = step(t)
        v = pl.robot.evaluate(pred[:25])
        target = ref.tcp_poses[j + 1]
        err = np.r_[
            target[:3, 3] - v.tcp_pose[:3, 3],
            pin.log3(target[:3, :3] @ v.tcp_pose[:3, :3].T),
        ]
        W = np.diag([1.0, 1.0, 1.0, 0.2, 0.2, 0.2])
        A = dt**2 * W @ v.tcp_jacobian @ da[pl.robot.v_indices, :]
        du = A.T @ np.linalg.solve(A @ A.T + 1e-7 * I, W @ err)
        t = np.clip(
            t + du * min(1.0, 3.0 / max(abs(du).max(), 1e-12)),
            -pl.torque_limits,
            pl.torque_limits,
        )
        if joint:
            t, status = redistribute(pl, s, t)
            log["tail_adjusted"] += int(status == 1)
            log["qp_failed"] += int(status == -1)
        u[j] = pl._canonical_control(t)
        x[j + 1] = step(t)
    return x, u


def repair(pl, pr, ref, raw, log):
    x = raw.mpc.xs[0].numpy().copy()
    u = raw.mpc.us[0].numpy().copy()
    for j, t in enumerate(u):
        tau, status = redistribute(pl, pl._native_state(x[j]), pl._native_control(t))
        u[j] = pl._canonical_control(tau)
        log["post_adjusted"] += int(status == 1)
        log["post_failed"] += int(status == -1)
    fixed = evaluate(pl, pr, ref, (x, u))
    log["post"] = metrics(fixed[4], fixed[5])
    log["accel_delta"] = float(np.max(abs(fixed[6][:-1] - raw.accelerations[:-1])))
    log["tcp_delta_mm"] = abs(log["post"]["tcp_mm"] - log["raw"]["tcp_mm"])
    if fixed[4]["accepted_for_task"] and np.isfinite(fixed[-1]):
        return retain(raw, *fixed)
    return None


def decide(pl, solve, mode, cut, ref, prev, initial_state, initial_guess):
    start = time.perf_counter()
    log = dict(
        cut=cut,
        selected=mode if cut else "cold",
        adjusted=0,
        prefix_adjusted=0,
        tail_adjusted=0,
        qp_failed=0,
        error="",
        seed=None,
        before=None,
        post=None,
        post_adjusted=0,
        post_failed=0,
        accel_delta=None,
        tcp_delta_mm=None,
    )
    chosen = pr = None
    if cut:
        pr = pl.build_problem(ref, prev, initial_state=initial_state)
        try:
            pair = correct(pl, pr, initial_guess, cut, "F4", log)
            if mode in ("G2", "G3", "G4"):
                pair = tracking_tail(pl, pr, ref, pair, cut, mode != "G2", log)
            v = evaluate(pl, pr, ref, pair)
            log["before"] = metrics(v[4], v[5])
            pair = project(pl, pr, *pair, False)
            chosen = evaluate(pl, pr, ref, pair)
            log["seed"] = metrics(chosen[4], chosen[5])
            if (
                log["seed"]["gap"] > pl.settings.gap_tolerance
                or max(log["seed"]["residual"], log["seed"]["contact"])
                > pl.settings.dynamics_tolerance
            ):
                raise FloatingPointError("inconsistent rollout")
            initial_guess = pair
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as err:
            log.update(error=str(err), selected="shift", seed=None)
            chosen = None
    log["prepare_ms"] = (time.perf_counter() - start) * 1000
    raw = solve(ref, prev, initial_guess=initial_guess, initial_state=initial_state)
    valid = bool(raw.diagnostics.get("accepted_for_task") and raw.mpc.usable[0])
    log["raw"] = metrics(raw.diagnostics, raw.forces_world)
    fixed = None
    t = time.perf_counter()
    if mode in ("G1", "G4") and not valid and "friction" in raw.diagnostics["failures"]:
        if pr is None:
            pr = pl.build_problem(ref, prev, initial_state=initial_state)
        fixed = repair(pl, pr, ref, raw, log)
    keep = bool(
        not valid and fixed is None and chosen and chosen[4]["accepted_for_task"]
    )
    res = fixed if fixed is not None else retain(raw, *chosen) if keep else raw
    log.update(
        post_ms=(time.perf_counter() - t) * 1000,
        repaired=fixed is not None,
        retained=keep,
        raw_ok=valid,
        final=metrics(res.diagnostics, res.forces_world),
        iterations=int(raw.mpc.iterations[0]),
        solver_ms=raw.solve_time_s * 1000,
    )
    return res, log


def snapshot(c, h, k, path):
    with np.load(path) as a:
        z = dict(a)
    ref = StandingReference(**{f.name: z[f.name] for f in fields(StandingReference)})
    i = int(z["seq"]) - 1
    old = read(source(c, h, k))["plans"][i]
    rows = []
    with driver.loaded.payload(c["kg"], (0.0, c["dy"] / 1000, 0)):
        robot, _ = robot_task(c)
        for mode in MODES:
            pl = StandingWholeBodyPlanner(
                robot, replace(p.PS, max_iterations=k), z["initial"]
            )
            np.testing.assert_array_equal(pl.anchors, z["anchors"])
            np.testing.assert_array_equal(pl.base_anchor, z["base"])
            seed = z["shift_x"].copy(), z["shift_u"].copy()
            res, log = decide(
                pl, pl.solve, mode, int(z["cut"]), ref, z["previous"], z["state"], seed
            )
            if log["seed"] is None:
                pr = pl.build_problem(ref, z["previous"], initial_state=z["state"])
                v = evaluate(pl, pr, ref, seed)
                log["seed"] = metrics(v[4], v[5])
            if mode == "G0":
                np.testing.assert_allclose(
                    log["final"]["margin_N"],
                    read(source(c, h, k).parent / f"audit_{k}.json")["calls"][i][
                        "final"
                    ]["margin_N"],
                    atol=1e-9,
                    rtol=0,
                )
                np.testing.assert_allclose(
                    log["final"]["gap"], old["gap"], atol=1e-10, rtol=0
                )
                assert not log["final"]["valid"] and log["final"][
                    "failures"
                ] == "|".join(old["failures"])
            rows.append(dict(history=h, mode=mode, dy=c["dy"], cap=k, seq=i + 1, **log))
    assert rows[0]["raw"] == rows[1]["raw"]
    path.with_suffix(".json").write_text(json.dumps(rows, allow_nan=False))
    print(path.name, [r["final"]["valid"] for r in rows], flush=True)


def verify(root):
    s = read(root / "source.json")
    if sha(OLD / "config.json") != s["config"]:
        raise ValueError("config")
    for f, v in s["scripts"].items():
        if sha(HERE / f) != v:
            raise ValueError(f)
    batch = jobs(root, setup())
    for c, h, k, path in batch:
        if (
            sha(source(c, h, k)) != s["inputs"][path.name]
            or sha(path) != read(root / "snapshots.json")[path.name]
        ):
            raise ValueError(path)
    return batch


if __name__ == "__main__":
    root = Path(sys.argv[1])
    batch = verify(root)
    lock(
        root / "methods.json",
        dict(
            script=sha(Path(__file__)),
            source=sha(root / "source.json"),
            snapshots=sha(root / "snapshots.json"),
        ),
    )
    workers([t for t in batch if not t[-1].with_suffix(".json").exists()], snapshot)
    lock(
        root / "paired.json",
        {path.name: sha(path.with_suffix(".json")) for *_, path in batch},
    )
