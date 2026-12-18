"""E0..E4 single-budget seed selection; no trajectory bank."""

from dataclasses import fields, replace
import sys, json, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from go2_z1_b92f2e_capture import (
    OLD,
    HERE,
    p,
    driver,
    read,
    sha,
    setup,
    jobs,
    workers,
    source,
    robot_task,
    lock,
    project,
)
from go2_z1_b92f2d import retain, native, metrics
from go2_z1_b92f2c import StandingReference, StandingWholeBodyPlanner

MODES = ["E0", "E1", "E2", "E3", "E4"]


def redistribute(pl, x, u):
    """Preserve generalized acceleration via an internal contact-force increment."""
    node = pl._independent_node(x, u)
    J = node["jacobian"]
    f = node["forces"].ravel()
    s = pl.settings
    cone = np.array(
        [[a, b, s.friction] for a in (-1, 1) for b in (-1, 1)] + [[0, 0, 1], [0, 0, -1]]
    )
    C = np.kron(np.eye(4), cone)
    target = np.tile([1.0] * 4 + [s.normal_min, -s.normal_max], 4)
    if np.all(C @ f >= target):
        return u, 0
    Z = np.linalg.svd(J[:, :6].T, full_matrices=True)[2][6:].T
    T = -J[:, 6:].T @ Z
    A = np.vstack([C @ Z, T, -T])
    b = np.r_[target - C @ f, -pl.torque_limits - u, u - pl.torque_limits]
    res = minimize(
        lambda z: 0.5 * z @ z,
        np.zeros(6),
        jac=lambda z: z,
        method="SLSQP",
        constraints={"type": "ineq", "fun": lambda z: A @ z - b, "jac": lambda z: A},
        options={"maxiter": 30, "ftol": 1e-10},
    )
    if res.success and np.min(A @ res.x - b) >= -1e-7:
        return np.clip(u + T @ res.x, -pl.torque_limits, pl.torque_limits), 1
    return u, -1


def corrected(pl, pr, seed, cut, mode, log):
    x, u = (a.copy() for a in seed)
    if mode == "E1":
        return project(pl, pr, x, u, True)
    # Restrict the backward pass to the part inherited from the approved plan.
    import crocoddyl

    prefix = crocoddyl.ShootingProblem(
        pr.x0, list(pr.runningModels)[:cut], pr.terminalModel
    )
    x[: cut + 1], u[:cut] = project(pl, prefix, x[: cut + 1], u[:cut], True)
    if mode == "E2":
        return x, u
    # Rejoin the held Shift tail by feedback, then redistribute contact forces.
    tail = crocoddyl.ShootingProblem(
        np.r_[pl._native_state(x[cut]), pl._native_control(u[cut - 1])],
        list(pr.runningModels)[cut:],
        pr.terminalModel,
    )
    tx, tu = project(pl, tail, seed[0][cut:], seed[1][cut:], True)
    x[cut:] = tx
    for j, t in enumerate(tu, cut):
        tau, status = redistribute(pl, pl._native_state(x[j]), pl._native_control(t))
        u[j] = pl._canonical_control(tau)
        log["adjusted"] += int(status == 1)
        log["qp_failed"] += int(status == -1)
    return x, u


def evaluate(pl, pr, ref, pair):
    x, u = pair
    nx, nu = native(pl, pr, x, u)
    d, f, a = pl.validate_candidate(pr, nx, nu, ref)
    cost = float(pr.calc(list(nx), list(nu)))
    if f is None or not np.isfinite(cost):
        raise FloatingPointError("nonfinite seed")
    return (x, u, nx, nu, d, f, a, cost)


def rank(candidate):
    d = candidate[4]
    # Fail closed on support or kinematic violations before comparing defects.
    return (
        not d["accepted_for_task"],
        len(set(d["failures"]) - {"dynamics_gap"}),
        not d["tracking_passed"],
        max(d["max_violations"].values()),
        d["max_dynamics_gap"],
        candidate[-1],
    )


def decide(pl, solve, mode, cut, ref, prev, initial_state, initial_guess):
    start = time.perf_counter()
    log = dict(
        cut=cut,
        selected="cold" if not cut else mode,
        adjusted=0,
        qp_failed=0,
        error="",
        seed=None,
        original=None,
        projected=None,
    )
    chosen = None
    if cut and mode != "E0":
        pr = pl.build_problem(ref, prev, initial_state=initial_state)
        try:
            pair = corrected(pl, pr, initial_guess, cut, mode, log)
            chosen = evaluate(pl, pr, ref, pair)
            log["projected"] = metrics(chosen[4], chosen[5])
        except (FloatingPointError, ValueError, np.linalg.LinAlgError) as err:
            log.update(error=str(err), selected="E0")
            chosen = None
        if mode == "E4":
            orig = evaluate(pl, pr, ref, initial_guess)
            log["original"] = metrics(orig[4], orig[5])
            if chosen is None or rank(orig) < rank(chosen):
                chosen = orig
                log["selected"] = "E0"
            else:
                log["selected"] = "E3"
        if chosen is not None:
            initial_guess = chosen[:2]
            log["seed"] = metrics(chosen[4], chosen[5])
    log["prepare_ms"] = (time.perf_counter() - start) * 1000
    raw = solve(ref, prev, initial_guess=initial_guess, initial_state=initial_state)
    valid = bool(raw.diagnostics.get("accepted_for_task") and raw.mpc.usable[0])
    keep = bool(
        mode == "E4" and not valid and chosen and chosen[4]["accepted_for_task"]
    )
    res = retain(raw, *chosen) if keep else raw
    log.update(
        raw=metrics(raw.diagnostics, raw.forces_world),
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
            if mode == h:
                np.testing.assert_allclose(
                    log["final"]["gap"], old["gap"], atol=1e-10, rtol=0
                )
                assert not log["final"]["valid"] and log["final"][
                    "failures"
                ] == "|".join(old["failures"])
            rows.append(dict(history=h, mode=mode, dy=c["dy"], cap=k, seq=i + 1, **log))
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
