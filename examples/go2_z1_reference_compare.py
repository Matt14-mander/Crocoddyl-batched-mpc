"""Paired Go2-Z1 Box-FDDP replay. Requires the frozen W sources from df33f2e."""

import argparse
import hashlib
import json
import os
import platform
import sys
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter as now

import crocoddyl
import numpy as np
import phase_b_curves as curves
import pinocchio as pin
import scipy
import torch
from crocoddyl_batched_mpc.controllers.async_timing import ExecutionClock, ScheduledWWorker

from crocoddyl_batched_mpc.controllers.async_cpu import run_async_cpu_episode
from crocoddyl_batched_mpc.controllers.async_whole_body import (
    AsyncSettings,
    preview_window,
    shifted_seed,
)
from crocoddyl_batched_mpc.models.go2_arm import load_go2_arm
from crocoddyl_batched_mpc.planners.standing_whole_body import WholeBodySettings
from crocoddyl_batched_mpc.references.standing_arm import (
    StandingArmReferenceGenerator,
    model_identity,
    reach_task,
)

PS = WholeBodySettings(nodes=24)
ROOT = Path(sys.modules[WholeBodySettings.__module__].__file__).resolve().parents[3]
SEED = 20261216


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify(robot):
    manifest = ROOT / "docs/benchmarks/go2_z1_w_frozen_2026-11-14/manifest.json"
    m = json.loads(manifest.read_text())
    for k in ["source_sha256", "asset_sha256"]:
        for name, v in m[k].items():
            if digest((ROOT / name).read_bytes()) != v:
                raise ValueError(name)
    if model_identity(robot) != m["model_id"]:
        raise ValueError("wrong model")
    return dict(
        baseline=m["baseline_id"],
        manifest=digest(manifest.read_bytes()),
        model=m["model_id"],
        source_count=len(m["source_sha256"]),
        asset_count=len(m["asset_sha256"]),
        settings=asdict(PS),
        seed=SEED,
        platform=platform.platform(),
        python=sys.version,
        affinity=sorted(os.sched_getaffinity(0)),
        versions={x.__name__: x.__version__ for x in (torch, np, scipy, pin, crocoddyl)},
        scripts={p.name: digest(p.read_bytes()) for p in (Path(__file__), Path(curves.__file__))},
    )


def task(robot, name, index):
    from go2_z1_stance_demo import high_low_task

    q = robot.standing_configuration()
    if name == "high_low":
        q[19:] = [0, 1.1, -1.1, 0, 0, 0]
        t = np.arange(241) * 0.05
        pose = robot.evaluate(q).tcp_pose
        p, v, a = high_low_task(t, pose)
        if index:
            p[:, :3, 3] = pose[:3, 3] + 0.9 * (p[:, :3, 3] - pose[:3, 3])
            v *= 0.9
            a *= 0.9
        return StandingArmReferenceGenerator(
            robot,
            allow_base_rotation=True,
            base_translation_bound=(0.08, 0.06, 0.075),
            base_rotation_bound=0.3,
            max_iterations=200,
        ).generate(q, t, p, v, a)
    if name == "hold" and index:
        q[19] += 0.03
    t = np.arange(81 if name == "hold" else 121) * 0.05
    offset = [0, 0, 0] if name == "hold" else [0.01, 0.02 * (-1 if index else 1), 0]
    return StandingArmReferenceGenerator(robot).generate(
        q, t, *reach_task(t, robot.evaluate(q).tcp_pose, offset, return_to_start=True)
    )


def collect(robot, name, index, out):
    common = task(robot, name, index)
    clock = ExecutionClock(virtual=True, phase_costs={"before_sample": 0.002, "after_solve": 0.008})
    saved = []
    workers = []

    def factory(*args, **kwargs):
        worker = ScheduledWWorker(*args, execution=clock, latency=0.25, **kwargs)
        workers.append(worker)
        engine = worker.engine
        original = engine.solve

        def capture(req):
            packet, info = original(req)
            if info["seed"] == "shifted_acknowledged" and not req.snapshot.recovering:
                saved.append((req, engine.cached, engine.pending[2]))
            return packet, info

        engine.solve = capture
        return worker

    report, _, _ = run_async_cpu_episode(
        robot,
        common,
        settings=AsyncSettings(),
        planner_settings=PS,
        execution=clock,
        worker_factory=factory,
        faults={},
    )
    if not report["passed"]:
        raise ValueError((name, index, report["failures"], str(report["events"][:3])[:600]))
    engine = workers[0].engine
    taken = set()
    entries = []
    for frac in (0.2, 0.5, 0.8):
        req, cache, original_plan = min(
            (x for x in saved if x[0].sequence not in taken),
            key=lambda x: abs(x[0].snapshot.time - frac * common.guidance.times[-1]),
        )
        taken.add(req.sequence)
        snap = req.snapshot
        ack, t, prev, recovery = cache
        if ack != req.acknowledged_sequence:
            raise ValueError("invalid ack")
        w = preview_window(engine.robot, common, snap.time, PS, recovery=recovery)
        seed = shifted_seed(engine.robot, prev, t, snap.time, snap.state, PS)
        key = f"{name}-{index}-{int(frac * 100)}"
        ref = w.for_whole_body()
        check = engine.planner.solve(
            ref, snap.previous_torque, initial_guess=seed, initial_state=snap.state
        )
        np.testing.assert_array_equal(check.native_states, original_plan.native_states)
        np.testing.assert_array_equal(check.native_controls, original_plan.native_controls)
        path = out / (key + ".npz")
        np.savez_compressed(
            path,
            **vars(ref),
            state=snap.state,
            torque=snap.previous_torque,
            anchors=engine.planner.anchors,
            ack=ack,
            time=snap.time,
            prev_time=t,
            sequence=req.sequence,
            prev_x=prev.mpc.xs[0].numpy(),
            prev_u=prev.mpc.us[0].numpy(),
            seed_x=seed[0],
            seed_u=seed[1],
        )
        with np.load(path) as data:
            for field in vars(ref):
                np.testing.assert_array_equal(data[field], getattr(ref, field))
            for field, val in [
                ("seed_x", seed[0]),
                ("seed_u", seed[1]),
                ("anchors", engine.planner.anchors),
            ]:
                np.testing.assert_array_equal(data[field], val)
            seed = data["seed_x"], data["seed_u"]
        entries.append((key, engine, w, req, seed, digest(path.read_bytes())))
    return entries


def replay(entry, delta_op, points):
    key, e, w, req, seed, sha = entry
    s = req.snapshot
    start = now()
    ref = w.for_whole_body()
    delta = delta_op @ points
    com = ref.com_positions.copy()
    com[:, :2] += delta
    ref = replace(ref, com_positions=com)
    generated = now()
    plan = e.planner.solve(ref, s.previous_torque, initial_guess=seed, initial_state=s.state)
    solved = now()
    error = ""
    try:
        e.exporter.export(plan, w, sequence=req.sequence, initial_state=s.state)
    except ValueError as exc:
        error = str(exc)
    end = now()
    d = plan.diagnostics
    m = plan.mpc
    row = dict(
        snapshot=key,
        input_sha=sha,
        ref_sha=digest(com.tobytes()),
        time=s.time,
        seq=req.sequence,
        valid=not error,
        reason=error,
        failures=d["failures"],
        converged=bool(plan.converged),
        status=int(m.status[0]),
        iters=int(m.iterations[0]),
        cost=float(m.cost[0]),
        gap=float(d["max_dynamics_gap"]),
        torque_fraction=float(d["max_torque_fraction"]),
        tcp_mm=1000 * float(d["tcp_position_peak_m"]),
        jerk=float(0.05 * np.sum((np.diff(delta, n=3, axis=0) / 0.05**3) ** 2)),
        rms_mm=float(1000 * np.sqrt(np.mean(np.sum(delta**2, axis=1)))),
        peak_mm=float(1000 * np.linalg.norm(delta, axis=1).max()),
        generation_ms=1000 * (generated - start),
        solve_ms=1000 * plan.solve_time_s,
        validation_ms=1000 * d["validation_time_s"],
        build_ms=1000 * d["problem_build_time_s"],
        export_ms=1000 * (end - solved),
        total_ms=1000 * (end - start),
    )
    return row, plan.native_states, plan.native_controls


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    robot = load_go2_arm()
    metadata = verify(robot)
    methods = curves.operators()
    metadata["curve_max_errors"] = curves.checks()
    print("environment verified", metadata["versions"], flush=True)
    entries = []
    for name in ["hold", "reach", "high_low"]:
        for index in [0, 1]:
            entries.extend(collect(robot, name, index, out))
            print("snapshots", name, index, len(entries), flush=True)
    rng = np.random.default_rng(SEED)
    points = {}
    audit = []
    for entry in entries:
        key = entry[0]
        z = np.zeros((6, 2))
        z[1:-1] = rng.uniform(-1, 1, (4, 2))
        z /= np.linalg.norm(z, axis=1).max()
        points[key] = z.tolist()
        repeated = [replay(entry, methods[m], z * 0.015) for m in ("B5", "B5", "Q")]
        a, x, u = repeated[0]
        if not a["valid"]:
            raise ValueError(a)
        for j, (b, y, v) in enumerate(repeated[1:]):
            if any(a[k] != b[k] for k in ("iters", "status", "valid", "converged")):
                raise ValueError((a, b))
            if not j and a["ref_sha"] != b["ref_sha"]:
                raise ValueError("input drift")
            diffs = [float(np.max(np.abs(arr - arr2))) for arr, arr2 in ((x, y), (u, v))]
            if max(diffs) > (1e-8 if j else 0) or abs(a["cost"] - b["cost"]) > (1e-9 if j else 0):
                raise ValueError((key, diffs, a, b))
            audit.append(
                dict(
                    snapshot=key,
                    comparison="Q" if j else "repeat",
                    iters=a["iters"],
                    dx=diffs[0],
                    du=diffs[1],
                    dcost=abs(a["cost"] - b["cost"]),
                    sha=a["input_sha"],
                )
            )
        for m in ("L", "BS", "J"):
            replay(entry, methods[m], z * 0.015)
    metadata.update(points=points, b0=audit)
    (out / "b0.json").write_text(json.dumps(metadata, indent=2))
    print("B0 passed", len(audit), flush=True)
    steps = []
    for rep in range(3):
        for i in rng.permutation(len(entries)):
            for amp in rng.permutation([5, 15, 30]):
                for m in rng.permutation(list(methods)):
                    steps.append((rep, int(i), int(amp), str(m)))
    (out / "order.json").write_text(json.dumps(steps))
    with (out / "runs.jsonl").open("x") as f:
        for order, (rep, i, amp, m) in enumerate(steps):
            entry = entries[i]
            key = entry[0]
            row, _, _ = replay(entry, methods[m], np.array(points[key]) * (amp * 0.001))
            row.update(order=order, repeat=rep, amp=amp, method=m)
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
            if (order + 1) % 90 == 0:
                print("pilot", order + 1, flush=True)
    with (out / "script.jsonl").open("x") as f:
        for entry in entries:
            row, _, _ = replay(entry, methods["L"], np.zeros((6, 2)))
            print(json.dumps(row, allow_nan=False), file=f)
    print("done", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)
