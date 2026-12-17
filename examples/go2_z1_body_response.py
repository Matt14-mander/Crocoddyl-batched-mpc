"""Differential body-reference response under the frozen Crocoddyl planning model."""

import argparse
import json
from dataclasses import replace
from itertools import product
from pathlib import Path
from time import perf_counter

import go2_z1_reference_matched as previous
import numpy as np
import phase_b_response as metrics
import pinocchio as pin
import torch

pilot = previous.pilot
matched = previous.matched
WEIGHTS = (100, 400, 1600)
SEED = 2026121703


def solve(engine, ref, window, req, init):
    s = req.snapshot
    begin = perf_counter()
    plan = engine.planner.solve(ref, s.previous_torque, initial_guess=init, initial_state=s.state)
    end = perf_counter()
    d = plan.diagnostics
    error = ""
    try:
        engine.exporter.export(plan, window, sequence=req.sequence, initial_state=s.state)
    except ValueError as exc:
        error = str(exc)
    export = perf_counter()
    row = dict(
        valid=not error,
        error=error,
        converged=bool(plan.converged),
        iterations=int(plan.mpc.iterations[0]),
        failures=d["failures"],
        solver_error=d["solver_error"],
        solve_ms=1000 * plan.solve_time_s,
        replay_ms=1000 * (export - begin),
        export_ms=1000 * (export - end),
    )
    if not d["finite"] or "max_dynamics_gap" not in d:
        return row, None
    row.update(
        tcp_mm=1000 * float(d["tcp_position_peak_m"]),
        torque_fraction=float(d["max_torque_fraction"]),
        gap=float(d["max_dynamics_gap"]),
        cost=float(plan.mpc.cost[0]),
    )
    robot = engine.robot
    fk = robot.model.createData()
    com = np.stack(
        [pin.centerOfMass(robot.model, fk, x[:25]).copy()[:2] for x in plan.native_states]
    )
    return row, (com, plan.native_states[:, :2].copy(), plan.mpc.us[0].numpy().copy())


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    robot = pilot.load_go2_arm()
    old = json.loads((previous.SOURCE / "b0.json").read_text())
    info = pilot.verify(robot)
    for k in ("model", "manifest", "scripts", "versions"):
        if old[k] != info[k]:
            raise ValueError(k)
    for p in map(Path, (__file__, metrics.__file__, previous.__file__, matched.__file__)):
        info["scripts"][p.name] = pilot.digest(p.read_bytes())
    info.update(weights=WEIGHTS, seed=SEED)
    (out / "config.json").write_text(json.dumps(info, indent=2))
    data = list(previous.entries(robot, old))
    print("18 baseline checks passed", flush=True)
    rng = np.random.default_rng(SEED)
    ops = matched.matrices()
    samples = {}
    with (out / "runs.jsonl").open("x") as f:
        for i in rng.permutation(len(data)):
            key, engines, w, req, warm, sha, points, cold = data[i]
            nominal = w.for_whole_body()
            signals = {m: ops[m] @ matched.scaled(ops[m], points, "rms") for m in ("BC", "SC")}
            for m, a in signals.items():
                samples[key + "_" + m] = a
            configs = list(product(WEIGHTS, ("warm", "cold")))
            rng.shuffle(configs)
            for weight, start in configs:
                engine = engines[100]
                # CachedWholeBodyPlanner's key includes the complete immutable settings.
                engine.planner.settings = replace(pilot.PS, com_weight=weight)
                init = warm if start == "warm" else cold
                group = dict(snapshot=key, sha=sha, weight=weight, start=start)
                variants = list(product(signals, ("com", "base", "both")))
                rng.shuffle(variants)
                for m, channel in [("zero", "zero")] + variants:
                    signal = signals.get(m, np.zeros((25, 2)))
                    ref = metrics.perturb(nominal, signal, channel)
                    row, y = solve(engine, ref, w, req, init)
                    uid = f"{key}_{weight}_{start}_{m}_{channel}"
                    row.update(group, method=m, channel=channel, uid=uid)
                    if y is not None:
                        samples[uid] = np.column_stack(
                            [y[0], y[1], np.vstack([y[2], np.zeros(18)])]
                        )
                    if m == "zero":
                        baseline = y
                        if y is None or not row["valid"]:
                            raise ValueError(row)
                    elif y is not None:
                        row.update(
                            com=metrics.response(signal, y[0], baseline[0]),
                            base=metrics.response(signal, y[1], baseline[1]),
                            first_torque_Nm=float(np.linalg.norm(y[2][0] - baseline[2][0])),
                            torque_rms_Nm=float(
                                np.sqrt(np.mean(np.sum((y[2] - baseline[2]) ** 2, axis=1)))
                            ),
                        )
                    print(json.dumps(row, allow_nan=False), file=f, flush=True)
            print(key, flush=True)
    np.savez_compressed(out / "trajectories.npz", **samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)
