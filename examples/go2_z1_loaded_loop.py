"""Fixed-support reaching: matched payload, external TCP trajectory and body interventions."""

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import go2_z1_body_loop as loop
import numpy as np
import phase_b_loaded as loaded
import torch
from go2_z1_tail_loop import fill
from phase_b_curves import basis
from phase_b_response import perturb
from scipy.interpolate import BSpline

p = loop.pilot


def body(t, method, mm, *, early=False, lateral_mm=0):
    s = np.clip(np.minimum(t - 1, (7 if early else 8) - t) / 3, 0, 1)
    if method == "BC":
        z = basis(s, 5)[:, 3:].sum(axis=1)
    elif method == "SC":
        z = BSpline(np.r_[np.zeros(4), 1 / 3, 2 / 3, np.ones(4)], [0, 0, 0, 1, 1, 1], 3)(s)
    else:
        raise ValueError(method)
    return np.column_stack((mm * 0.001 * z, lateral_mm * 0.001 * z))


def consistent(pl, ref, seed, cut):
    """Preserve TCP and stance to first order at each uncovered knot."""
    robot = pl.robot
    states = ref.nominal_states.copy()
    shifts = []
    for k in range(cut, len(states)):
        q = states[k, :25]
        v = robot.evaluate(q)
        constraints = np.vstack([v.foot_jacobians.reshape(12, 24), v.tcp_jacobian])
        z = np.linalg.svd(constraints, full_matrices=True)[2][18:].T
        base = robot.frame_pose(q, "base")[:3, :3]
        j = np.vstack([v.com_jacobian[:2], np.pad(base[:2], ((0, 0), (0, 21)))])
        err = np.r_[ref.com_positions[k, :2] - v.com[:2], ref.base_poses[k, :2, 3] - q[:2]]
        w = np.diag([pl.settings.com_weight] * 2 + [pl.settings.base_weight] * 2)
        a = j @ z
        reg = np.diag(
            np.r_[np.zeros(3), np.full(3, pl.settings.base_weight), np.ones(12), np.full(6, 0.1)]
        )
        dq = z @ np.linalg.solve(a.T @ w @ a + z.T @ reg @ z + 1e-7 * np.eye(6), a.T @ w @ err)
        dq *= min(1, 0.12 / max(1e-12, np.max(abs(dq))))
        shifts.append(dq)
        states[k, :25] = robot.integrate(q, dq)
    states[cut:, 25:] += np.gradient(np.array(shifts), pl.settings.dt, axis=0)
    return fill(pl, replace(ref, nominal_states=states), seed, cut)


def episode(robot, common, method, mm, init, cap, folder, *, lateral_mm=0, height_mm=0,
            pitch_deg=0, roll_deg=0, record_events=False):
    name = f"{method}_{mm}_{init}_{cap}"
    clock = p.ExecutionClock(
        virtual=True, phase_costs={"before_sample": 0.002, "after_solve": 0.008}
    )
    plans = []

    def factory(*args, **kw):
        worker = p.ScheduledWWorker(*args, execution=clock, latency=0.25, **kw)
        e = worker.engine
        original = e.solve
        solve = e.planner.solve

        def capture(req):
            def inject(ref, *a, **opts):
                signal = body(req.snapshot.time + ref.times, method, mm, lateral_mm=lateral_mm)
                ref = perturb(ref, signal, "both")
                if height_mm:
                    dz = body(req.snapshot.time + ref.times, method, height_mm)[:, 0]
                    com, base = ref.com_positions.copy(), ref.base_poses.copy()
                    com[:, 2] += dz
                    base[:, 2, 3] += dz
                    ref = replace(ref, com_positions=com, base_poses=base)
                if pitch_deg or roll_deg:
                    from phase_b85 import orient
                    envelope = body(req.snapshot.time + ref.times, method, 1000)[:, 0]
                    ref = orient(ref, envelope, pitch_deg, roll_deg)
                started = perf_counter()
                cut = None
                if e.cached is not None:
                    shift = (req.snapshot.time - e.cached[1]) / p.PS.dt
                    if 0 < shift < p.PS.nodes and abs(shift - round(shift)) < 1e-7:
                        cut = p.PS.nodes - round(shift)
                        if init != "shift":
                            fn = {"nominal": fill, "consistent": consistent}[init]
                            opts["initial_guess"] = fn(e.planner, ref, opts["initial_guess"], cut)
                prepared = perf_counter()
                plan = solve(ref, *a, **opts)
                plans.append(
                    dict(
                        seq=req.sequence,
                        cut=cut,
                        t=req.snapshot.time,
                        fill_ms=(prepared - started) * 1000,
                        solver_ms=plan.solve_time_s * 1000,
                        total_ms=(perf_counter() - started) * 1000,
                        iters=int(plan.mpc.iterations[0]),
                        converged=bool(plan.converged),
                        valid=bool(plan.diagnostics.get("accepted_for_task", False)),
                        failures=plan.diagnostics["failures"],
                        gap=plan.diagnostics.get("max_dynamics_gap"),
                        violations=plan.diagnostics.get("max_violations"),
                        plan_tcp_m=plan.diagnostics.get("tcp_position_peak_m"),
                        min_normal=plan.diagnostics.get("min_normal_force_N"),
                    )
                )
                return plan

            e.planner.solve = inject
            return original(req)

        e.solve = capture
        return worker

    report, trace, _ = p.run_async_cpu_episode(
        robot,
        common,
        settings=p.AsyncSettings(),
        planner_settings=replace(p.PS, max_iterations=cap),
        execution=clock,
        worker_factory=factory,
        faults={},
    )
    t = trace["times"]
    tau = trace["torques"]
    ratios = np.abs(tau) / robot.torque_limits
    hold = (t >= 4) & (t <= 5)
    arm = ratios[:, -6:]
    q = trace["states"][:, :25]
    target = common.guidance.samples[80].tcp_pose[:3, 3]
    tcp = (
        np.stack([robot.evaluate(x).tcp_pose[:3, 3] for x in q[hold][::5]])
        if hold.any()
        else np.empty((0, 3))
    )
    errors = np.linalg.norm(tcp - target, axis=1) * 1000
    row = {
        k: report[k]
        for k in (
            "passed",
            "failures",
            "termination",
            "metrics",
            "accepted",
            "requests",
            "original_task_tcp_peak_m",
            "original_task_tcp_rmse_m",
            "integrated_duration_s",
            "modes",
        )
    }
    row.update(
        plans=plans,
        method=method,
        mm=mm,
        init=init,
        cap=cap,
        arm_peak=float(arm.max()),
        leg_peak=float(ratios[:, :12].max()),
        peak_joint=int(arm.max(axis=0).argmax() + 1),
        hold_arm=float(arm[hold[1:]].max()) if len(errors) else None,
        hold_error_mm=float(errors.max()) if len(errors) else None,
        base_mm=float(1000 * np.mean(q[hold, 0] - q[0, 0])) if len(errors) else None,
        complete=bool(
            report["passed"]
            and report["original_task_tcp_peak_m"] <= 0.005
            and report["integrated_duration_s"] >= 10.4999
            and len(errors) > 0
            and errors.max() <= 5
        ),
        rejections=[
            x.get("reason")
            for x in report["events"]
            if x["kind"] == "delivery" and not x["accepted"]
        ],
    )
    if lateral_mm:
        row["lateral_mm"] = lateral_mm
    if height_mm:
        row["height_mm"] = height_mm
    if record_events or pitch_deg or roll_deg:
        row.update(pitch_deg=pitch_deg, roll_deg=roll_deg,
                   deliveries=[e for e in report["events"] if e["kind"] == "delivery"])
    np.savez_compressed(
        folder / (name + ".npz"),
        t=t,
        q=q,
        tau=tau,
        forces=trace["forces"],
        hold_tcp=tcp,
        target=target,
        applied=trace["controls"][:, 2],
        modes=trace["modes"],
        guidance=trace["tcp_reference"][:, :3, 3],
    )
    (folder / (name + ".json")).write_text(
        json.dumps(row, default=lambda x: x.item(), allow_nan=False)
    )
    print(
        folder.name,
        name,
        row["complete"],
        row["accepted"],
        round(row["original_task_tcp_peak_m"] * 1000, 3),
        round(row["arm_peak"], 4),
        flush=True,
    )


def group(job):
    out, dist, mass, cases = job
    folder = out / f"d{dist}_m{mass}"
    folder.mkdir()
    empty = p.load_go2_arm()
    with loaded.payload(mass):
        r = p.load_go2_arm()
        try:
            common = loaded.reach(r, dist * 0.001)
        except ValueError as exc:
            (folder / "ik_error.txt").write_text(str(exc))
            print(folder.name, exc, flush=True)
            return
        for x in common.nominal_states[::20]:
            loaded.check(empty, r, mass, x[:25])
        (folder / "model.json").write_text(
            json.dumps(
                dict(
                    id=p.model_identity(r),
                    mass=r.total_mass,
                    limits=r.torque_limits.tolist(),
                    target=common.guidance.samples[80].tcp_pose.tolist(),
                )
            )
        )
        for args in cases:
            try:
                episode(r, common, *args, folder)
            except (ValueError, RuntimeError, FloatingPointError) as exc:
                print(folder.name, args, repr(exc), flush=True)
                (folder / ("_".join(map(str, args)) + ".error")).write_text(repr(exc))


def main(out, distances, masses, cases, workers=4):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    meta = p.verify(p.load_go2_arm())
    meta.update(
        cases=cases,
        distances=distances,
        masses=masses,
        script=p.digest(Path(__file__).read_bytes()),
        payload_script=p.digest(Path(loaded.__file__).read_bytes()),
    )
    (out / "config.json").write_text(json.dumps(meta, indent=2))
    jobs = [(out, d, m, cases) for d in distances for m in masses]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork")) as pool:
        list(pool.map(group, jobs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--distances", type=int, nargs="+", required=True)
    parser.add_argument("--masses", type=float, nargs="+", required=True)
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    main(
        args.output,
        args.distances,
        args.masses,
        [(m, int(v), i, int(c)) for m, v, i, c in (s.split(":") for s in args.cases)],
        args.workers,
    )
