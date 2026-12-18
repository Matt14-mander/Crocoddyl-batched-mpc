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
    """Finite horizon affine tracking, followed by bounded nonlinear rollout."""
    import pinocchio as pin
    from go2_z1_b92f2d import native

    x, u = pair
    nx, nu = native(pl, pr, x, u)
    pr.calc(list(nx), list(nu))
    pr.calcDiff(list(nx), list(nu))
    gains = []
    P = np.zeros((66, 66))
    b = np.zeros(66)
    for j in reversed(range(cut, len(u))):
        v = pl.robot.evaluate(x[j + 1, :25])
        target = ref.tcp_poses[j + 1]
        err = np.r_[
            target[:3, 3] - v.tcp_pose[:3, 3],
            pin.log3(target[:3, :3] @ v.tcp_pose[:3, :3].T),
        ]
        J = np.zeros((6, 66))
        J[:, pl.robot.v_indices] = v.tcp_jacobian
        W = np.diag([2e4] * 3 + [800] * 3)
        P += J.T @ W @ J + np.diag(np.repeat([100.0, 1.0, 0.001], [24, 24, 18]))
        b -= J.T @ W @ err
        A, B = pr.runningDatas[j].Fx, pr.runningDatas[j].Fu
        K = -np.linalg.solve(
            0.01 * np.eye(18) + B.T @ P @ B, B.T @ np.column_stack((P @ A, b))
        )
        gains.append(K)
        b = A.T @ (b + P @ B @ K[:, -1])
        P = A.T @ P @ (A + B @ K[:, :-1])
        P = (P + P.T) / 2
    base = evaluate(pl, pr, ref, pair)

    def score(v):
        d = v[4]
        return (
            not d["accepted_for_task"],
            not d["feasible"],
            d["tcp_position_peak_m"] + 0.2 * d["tcp_rotation_peak_rad"],
        )

    best = base
    log["tail_scale"] = 0.0
    for scale in (1.0, 0.5):
        states = x.copy()
        controls = u.copy()
        cur = nx[cut].copy()
        for j in range(cut, len(u)):
            K = gains[len(u) - 1 - j]
            delta = K[:, :-1] @ pl.state.diff(nx[j], cur) + scale * K[:, -1]
            t = np.clip(
                nu[j] + np.clip(delta, -3.0, 3.0), -pl.torque_limits, pl.torque_limits
            )
            if joint:
                t, status = redistribute(pl, cur[:49], t)
                log["tail_adjusted"] += int(status == 1)
                log["qp_failed"] += int(status == -1)
            controls[j] = pl._canonical_control(t)
            data = pr.runningDatas[j]
            pr.runningModels[j].calc(data, cur, t)
            cur = data.xnext.copy()
            states[j + 1] = pl._canonical_state(cur)
        candidate = evaluate(pl, pr, ref, (states, controls))
        if score(candidate) < score(best):
            best = candidate
            log["tail_scale"] = scale
    return best[:2]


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
