"""F2-C paired single-request replay. Never advance the closed loop."""

import json, sys, time, subprocess
from pathlib import Path
from dataclasses import fields, replace
import numpy as np
from go2_z1_b92f2c_capture import B, p, driver, torch, sha, read, HERE
from phase_b92e import write
from crocoddyl_batched_mpc.planners.standing_whole_body import (
    StandingReference,
    StandingWholeBodyPlanner,
)


def native(pl, pr, x, u):
    a = np.stack([pl._native_control(t) for t in u])
    return (
        np.stack(
            [
                np.r_[pl._native_state(s), pr.x0[49:] if i == 0 else a[i - 1]]
                for i, s in enumerate(x)
            ]
        ),
        a,
    )


def project(pl, pr, x, u, feedback):
    nx, nu = native(pl, pr, x, u)
    if feedback:
        pr.calc(list(nx), list(nu))
        pr.calcDiff(list(nx), list(nu))
        Q = np.diag(np.repeat([100.0, 1.0, 0.001], [24, 24, 18]))
        P = Q
        K = []
        for i in reversed(range(len(u))):
            data = pr.runningDatas[i]
            A, G = data.Fx, data.Fu
            gain = -np.linalg.solve(0.01 * np.eye(18) + G.T @ P @ G, G.T @ P @ A)
            K.append(gain)
            P = Q + A.T @ P @ (A + G @ gain)
            P = (P + P.T) / 2
    states = [pr.x0.copy()]
    for i in range(len(u)):
        if feedback:
            nu[i] = np.clip(
                nu[i] + K.pop() @ pl.state.diff(nx[i], states[-1]),
                -pl.torque_limits,
                pl.torque_limits,
            )
        data = pr.runningDatas[i]
        pr.runningModels[i].calc(data, states[-1], nu[i])
        states.append(data.xnext.copy())
    return np.stack([pl._canonical_state(s) for s in states]), np.stack(
        [pl._canonical_control(a) for a in nu]
    )


def metrics(d, f):
    if not d["finite"]:
        raise ValueError("nonfinite")
    return dict(
        valid=int(d["accepted_for_task"]),
        feasible=int(d["feasible"]),
        failures="|".join(d["failures"]),
        gap=d["max_dynamics_gap"],
        residual=d["max_dynamics_residual"],
        contact=d["max_contact_residual"],
        margin_N=float((p.PS.friction * f[:, :, 2] - abs(f[:, :, :2]).sum(2)).min()),
        tcp_mm=1000 * d["tcp_position_peak_m"],
    )


def run(robot, z, cap, mode):
    pl = StandingWholeBodyPlanner(
        robot, replace(p.PS, max_iterations=cap), z["initial"]
    )
    np.testing.assert_array_equal(pl.anchors, z["anchors"])
    np.testing.assert_array_equal(pl.base_anchor, z["base"])
    ref = StandingReference(**{k.name: z[k.name] for k in fields(StandingReference)})
    pr = pl.build_problem(ref, z["previous"], initial_state=z["state"])
    start = time.perf_counter()
    x, u = z["teacher_x"].copy(), z["teacher_u"].copy()
    if mode == "C0":
        x, u = z["shift_x"].copy(), z["shift_u"].copy()
    if mode == "C2":
        x[0] = z["state"]
    if mode in ("C3", "C4"):
        x, u = project(pl, pr, x, u, mode == "C4")
    ms = 1000 * (time.perf_counter() - start)
    d, f, _ = pl.validate_candidate(pr, *native(pl, pr, x, u), ref)
    row = dict(
        seed_ms=ms,
        initial_gap=d["initial_gap"],
        **{"seed_" + k: v for k, v in metrics(d, f).items()},
    )
    try:
        res = pl.solve(
            ref, z["previous"], initial_guess=(x, u), initial_state=z["state"]
        )
    except ValueError as e:
        if mode != "C1" or "initial_guess must start" not in str(e):
            raise
        return dict(**row, status="incompatible")
    return dict(
        **row,
        status="solved",
        iters=int(res.mpc.iterations[0]),
        solver_ms=res.solve_time_s * 1000,
        total_ms=res.diagnostics["total_time_s"] * 1000 + ms,
        converged=int(res.converged),
        **metrics(res.diagnostics, res.forces_world),
    )


def main(root):
    cfg = read(root / "lock.json")
    protocol = p.verify(p.load_go2_arm())
    for k in ("settings", "versions", "manifest", "model", "baseline"):
        if json.loads(json.dumps(protocol[k])) != cfg["protocol"][k]:
            raise ValueError(k)
    if (
        sha(B / "lock.json") != cfg["bank"]
        or sha(HERE / "go2_z1_b92f2c_capture.py") != cfg["capture"]
    ):
        raise ValueError("source")
    rows = []
    legacy = []
    if len(sys.argv) == 2:
        for h in ("oracle", "teacher"):
            for case in cfg["jobs"]:
                file = root / (h + "_" + case["name"] + ".json")
                if (
                    not file.exists()
                    or read(file)["script"] != sha(Path(__file__))
                    or read(file)["lock"] != sha(root / "lock.json")
                ):
                    subprocess.run(
                        [sys.executable, "-u", __file__, str(root), h, case["name"]],
                        check=True,
                    )
                batch = read(file)
                rows.extend(batch["rows"])
                legacy.extend(batch["legacy"])
            write(root / "results.csv", rows)
            if h == "oracle":
                write(root / "snapshot.csv", legacy)
        return
    for history in ("oracle", "teacher"):
        for c in cfg["jobs"]:
            name = c["name"]
            if [history, name] != sys.argv[2:]:
                continue
            path = root / f"{history}_{name}.npz"
            if sha(path) != cfg[history][path.name]:
                raise ValueError(name)
            with np.load(path) as a:
                z = dict(a)
            if z["time"] != 3.5:
                raise ValueError("time")
            oracle = read(B / name / "oracle" / "BC_-120_shift_50.json")["plans"][7][
                "gap"
            ]
            with driver.loaded.payload(c["kg"], (0.0, c["dy"] / 1000, 0)):
                robot = p.load_go2_arm()
                if p.model_identity(robot) != c["expected"]["model"]:
                    raise ValueError("model")
                for cap in (5, 10):
                    for mode in ("C0", "C1", "C2", "C3", "C4"):
                        r = dict(
                            history=history,
                            name=name,
                            dy=c["dy"],
                            cap=cap,
                            mode=mode,
                            **run(robot, z, cap, mode),
                        )
                        rows.append(r)
                        print(
                            history,
                            c["dy"],
                            cap,
                            mode,
                            r["seed_gap"],
                            r.get("gap"),
                            r.get("failures"),
                            flush=True,
                        )
                        if history == "oracle" and mode in ("C0", "C1"):
                            legacy.append(
                                dict(
                                    name=name,
                                    dy=c["dy"],
                                    seq=8,
                                    mode="shift" if mode == "C0" else "teacher",
                                    cap=cap,
                                    oracle_gap=oracle,
                                    **{k: r[k] for k in ("gap", "valid", "failures")},
                                )
                            )
            path.with_suffix(".json").write_text(
                json.dumps(
                    dict(
                        script=sha(Path(__file__)),
                        lock=sha(root / "lock.json"),
                        rows=rows,
                        legacy=legacy,
                    ),
                    allow_nan=False,
                )
            )


if __name__ == "__main__":
    torch.set_num_threads(1)
    main(Path(sys.argv[1]))
