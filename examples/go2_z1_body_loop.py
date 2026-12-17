"""Paired CPU feedback experiment. Virtual delivery, real Box-FDDP and torque integration."""

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import go2_z1_reference_compare as pilot
import numpy as np
import pinocchio as pin
import torch
from phase_b_curves import basis
from phase_b_response import perturb
from scipy.interpolate import BSpline

from crocoddyl_batched_mpc.controllers import async_cpu

CONFIGS = ((100, 100), (400, 100), (100, 3), (100, 5))
TASKS = ("hold", "reach", "high_low")


def signal(t, end, method, points):
    u = np.clip(np.asarray(t) / end, 0.0, 1.0)
    if method == "BC":
        values = basis(u, 5) @ points
    elif method == "SC":
        values = BSpline(np.r_[np.zeros(4), 1 / 3, 2 / 3, np.ones(4)], points, 3)(u)
    else:
        raise ValueError(method)
    # Common envelope gives zero velocity and acceleration at dwell boundaries.
    return values * (16 * u**2 * (1 - u) ** 2)[:, None]


def curve(end, method, index):
    pts = np.array([[0, 0], [1, 0.4], [0.5, -1], [-1, -0.2], [-0.3, 1], [0, 0]], float)
    if index:
        pts = pts @ np.array([[0, 1], [-1, 0]])
    raw = signal(np.linspace(0, end, 1001), end, method, pts)
    pts *= 0.015 / np.sqrt(np.mean(np.sum(raw**2, axis=1)))
    return lambda t: signal(t, end, method, pts)


def xy(sample):
    return np.r_[sample.com_position[:2], sample.base_pose[:2, 3]]


def episode(robot, common, index, weight, cap, method, channel, out):
    key = f"{weight}_{cap}_{method}_{channel}"
    duration = float(common.guidance.times[-1])
    command = (
        curve(duration, method, index) if channel != "zero" else lambda t: np.zeros((len(t), 2))
    )
    clock = pilot.ExecutionClock(
        virtual=True, phase_costs={"before_sample": 0.002, "after_solve": 0.008}
    )
    packets = {}
    guided = []
    plans = []

    class Observer(async_cpu.WholeBodyQP):
        def solve(self, q, v, reference, torque):
            res = super().solve(q, v, reference, torque)
            guided.append((reference.time, xy(reference), res.torques))
            return res

    def factory(*args, **kw):
        worker = pilot.ScheduledWWorker(*args, execution=clock, latency=0.25, **kw)
        engine = worker.engine
        original = engine.solve
        solve = engine.planner.solve

        def capture(req):
            def inject(ref, *a, **opts):
                ref = perturb(ref, command(req.snapshot.time + ref.times), channel)
                plan = solve(ref, *a, **opts)
                plans.append(
                    dict(
                        seq=req.sequence,
                        t=req.snapshot.time,
                        iterations=int(plan.mpc.iterations[0]),
                        converged=bool(plan.converged),
                        valid=bool(plan.diagnostics.get("accepted_for_task", False)),
                        ms=plan.solve_time_s * 1000,
                        gap=plan.diagnostics.get("max_dynamics_gap"),
                        first=plan.mpc.us[0, 0].tolist(),
                    )
                )
                return plan

            engine.planner.solve = inject
            packet, info = original(req)
            packets[req.sequence] = packet
            return packet, info

        engine.solve = capture
        return worker

    ps = replace(pilot.PS, com_weight=weight, max_iterations=cap)
    with patch.object(async_cpu, "WholeBodyQP", Observer):
        report, trace, _ = pilot.run_async_cpu_episode(
            robot,
            common,
            settings=pilot.AsyncSettings(),
            planner_settings=ps,
            execution=clock,
            worker_factory=factory,
            faults={},
        )
    t = trace["controls"][:, 1]
    rec = guided[3 : 3 + len(t)]
    np.testing.assert_allclose(t, [r[0] for r in rec], atol=1e-9, rtol=0)
    fk = robot.model.createData()

    def plant(x):
        return np.r_[pin.centerOfMass(robot.model, fk, robot.to_native_q(x[:25]))[:2], x[:2]]

    raw = np.full((len(t), 4), np.nan)
    for i, seq in enumerate(trace["controls"][:, 4]):
        p = packets.get(int(seq))
        if p is not None and p.times[0] <= t[i] <= p.valid_until:
            raw[i] = xy(p.sample(t[i]))
    np.savez_compressed(
        out / (key + ".npz"),
        t=t,
        d=command(t),
        raw=raw,
        guidance=np.stack([r[1] for r in rec]),
        plant=np.stack([plant(x) for x in trace["wbc_states"]]),
        torque=np.stack([r[2] for r in rec]),
        controls=trace["controls"],
        modes=trace["modes"],
        duration=duration,
    )
    row = {
        k: report[k]
        for k in (
            "passed",
            "failures",
            "termination",
            "metrics",
            "limits",
            "requests",
            "accepted",
            "missed_control_slots",
            "discarded_commands",
            "original_task_tcp_peak_m",
            "original_task_tcp_rmse_m",
            "modes",
            "integrated_duration_s",
        )
    }
    row.update(
        plans=plans,
        key=key,
        delivery=[
            {k: e.get(k) for k in ("at", "sequence", "accepted", "reason")}
            for e in report["events"]
            if e["kind"] == "delivery"
        ],
    )
    (out / (key + ".json")).write_text(json.dumps(row, default=lambda x: x.item(), allow_nan=False))
    print(out.name, key, row["passed"], row["accepted"], flush=True)


def group(args):
    out, name, index = args
    folder = out / f"{name}-{index}"
    folder.mkdir()
    robot = pilot.load_go2_arm()
    common = pilot.task(robot, name, index)
    for w, c in CONFIGS:
        episode(robot, common, index, w, c, "none", "zero", folder)
        for method in ("BC", "SC"):
            for channel in ("com", "both") if c == 100 else ("both",):
                episode(robot, common, index, w, c, method, channel, folder)


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    meta = pilot.verify(pilot.load_go2_arm())
    meta.update(configs=CONFIGS, latency=0.25, script=pilot.digest(Path(__file__).read_bytes()))
    (out / "config.json").write_text(json.dumps(meta, indent=2))
    jobs = [(out, n, i) for n in reversed(TASKS) for i in (0, 1)]
    with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context("fork")) as pool:
        list(pool.map(group, jobs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)
