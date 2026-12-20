"""L3-N1. Paired CUDA replay, no checkout or write in the nonlinear worktree."""

import argparse
import hashlib
import importlib.util
import io
import json
import statistics
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import torch

from crocoddyl_batched_mpc.contact_graph import ContactPreviewGraph
from crocoddyl_batched_mpc.models.go2_walk import Go2WalkMPC

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/benchmarks"
PIN = "fe3f65a5fdf506178d0662b57395a2063a64d3fb"
INPUTS = "state ref acc masks anchors warm".split()
OUTPUTS = "status usable iterations forces action".split()


def load_frozen(folder):
    package = "src/crocoddyl_batched_mpc"
    data = subprocess.check_output(["git", "archive", "--format=zip", PIN, package], cwd=ROOT)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        z.extractall(folder)
    spec = importlib.util.spec_from_file_location(
        "n1_frozen", Path(folder) / package / "__init__.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)


def snapshots():
    for name, filename, tick in [
        ("A3-5", "go2_l3a3_2026-12-20/h5_t50.pt", None),
        ("A3-10", "go2_l3a3_2026-12-20/h10_t39.pt", None),
        ("A42-5", "go2_l3b2_2026-12-20/requests.pt", 31),
        ("control-5", "go2_l3a3_2026-12-20/h5_t39.pt", None),
    ]:
        path = DATA / filename
        d = torch.load(path, map_location="cuda:0", weights_only=True)
        if tick is not None:
            assert d["usable"][:tick].all()
            for key in INPUTS + OUTPUTS:
                d[key] = d[key][tick].clone()
        else:
            assert d["prior_accepted"].all()
        assert (d["usable"] == name.startswith("control")).all()
        d["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        yield name, d


def stage_heights(mask, *, fixed_layout=False):
    # No preview beyond this snapshot. Do not assume that a terminal foot stays airborne.
    interior = {}
    for k in range(1, mask.size(1)):
        active = ~(mask[:, k - 1] | mask[:, k])
        if fixed_layout or active.any():
            mid = (
                active & ~mask[:, k - 2] & ~mask[:, k + 1]
                if 2 <= k < mask.size(1) - 1
                else torch.zeros_like(active)
            )
            interior[k] = (active, torch.where(mid, 5.0, 1.0).double())
    return interior


def shooting(d, seed, iterations, *, online=False):
    from functools import partial

    from n1_frozen.backends.native_step import native_step
    from n1_frozen.models.go2_condense import Forward
    from n1_frozen.models.go2_nodes import linearize_nodes
    from n1_frozen.models.go2_recovery import RecoverySQP
    from n1_frozen.models.go2_riccati import Riccati
    from n1_frozen.models.go2_scheduled_sqp import ScheduledSQP
    from n1_frozen.models.go2_shooting import Go2ShootingDynamics, go2_shooting_problem
    from n1_frozen.models.go2_solver_graphs import SolverGraphs

    x, ref, acc, mask, anchors = [d[k] for k in INPUTS[:-1]]
    if not online and (mask[:, 1:] & ~mask[:, :-1]).any():
        raise ValueError("N1 flow adapter excludes touchdown")
    model = Go2ShootingDynamics(device=x.device, dt=d["dt"])
    Q = torch.diag(d["state_weight"])
    R = torch.eye(12, device=x.device, dtype=x.dtype) * 1e-5
    p = go2_shooting_problem(
        model,
        mask,
        anchors,
        ref,
        torch.zeros_like(seed),
        Q,
        R,
        Q,
        u_init=seed,
        x_init=torch.cat((x[:, None], ref[:, 1:]), 1),
        regularization_init=1e-9,
        max_iterations=iterations,
    )
    target = (
        acc
        + 200 * model.manifold.diff(ref[:, 0], x)[:, None, :18]
        + 30 * (ref[:, :1, 19:] - x[:, None, 19:])
    )

    # Same acceleration tracking residual as the local QP, evaluated along the nonlinear rollout.
    for t, stage in enumerate(p.stage_dynamics):
        cost = p.cost_at(t)
        base, base_diff = cost.calc, cost.calc_diff

        def calc(y, u, base=base, stage=stage, a=target[:, t]):
            err = stage.contact_dynamics(y, u).acceleration - a
            return base(y, u) + 0.5 * (err.square() * d["acceleration_weight"]).sum(-1)

        def diff(y, u, base_diff=base_diff, stage=stage, a=target[:, t]):
            lx, lu, lxx, luu, lxu = base_diff(y, u)
            err = stage.contact_dynamics(y, u).acceleration - a
            fx, fu = stage.calc_diff(y, u)
            eye = torch.eye(36, dtype=y.dtype, device=y.device)
            ax = (fx[:, 18:] - eye[18:]) / stage.dt
            au = fu[:, 18:] / stage.dt
            wx, wu = ax.mT * d["acceleration_weight"], au.mT * d["acceleration_weight"]
            return (
                lx + (wx @ err[..., None]).squeeze(-1),
                lu + (wu @ err[..., None]).squeeze(-1),
                lxx + wx @ ax,
                luu + wu @ au,
                lxu + wx @ au,
            )

        cost.calc, cost.calc_diff = calc, diff

    class FlowRecovery(RecoverySQP):
        # RecoverySQP.__init__ requires an impact. Use the original continuous stage
        # constructor and the frozen adaptive direction, line search and recovery loop.
        def __init__(self):
            ScheduledSQP.__init__(self, p, minimum_normal_force=0.5, node_chunk=2)
            self.trial_mode = "cached"
            self.assembly = self.candidate_graphs = self.window_qp = self.qp_options = None
            self.single_graph = self.speed = False
            self.alpha_chunk = 1
            self.reserve = 4
            self.adaptive = self.recover = self.scaled = self.height = self.unload = True
            self.stats = {}
            self.lower = self.upper = x.new_zeros(12)
            self.qp_graphs = SolverGraphs()
            self.interior = stage_heights(mask, fixed_layout=online)
            torch.testing.assert_close(self.faces, d["force_matrix"])
            torch.testing.assert_close(self.c.torque_limits, d["torque_limits"])
            active = mask.repeat_interleave(6, -1)
            torch.testing.assert_close(self.bound, active * d["force_bound"])
            self.bound -= active * d["margin"]
            release = mask[:, :-1] & ~mask[:, 1:]
            upper = self.bound[:, :-1, 5::6]
            upper.copy_(torch.where(release, upper.clamp_max(30.0), upper))

        def _trial(self, x0, u):
            return self.qp_graphs._run("n1_trial", super()._trial, x0, u)

        def _assemble(self, x, u, f, restore):
            return self.qp_graphs._run("n1_assemble", super()._assemble, x, u, f, restore)

    s = FlowRecovery()
    if online:
        s.acc_target = target
    pool = s.qp_graphs
    step = partial(
        native_step,
        p,
        linearize_trajectory=partial(linearize_nodes, chunk=p.horizon, graphs=pool),
        backward=Riccati(False, pool),
        forward=Forward(s, pool),
    )
    return s, step


def audit(d, m, xs, u, ok, *, tensor_only=False):
    state = d["state"]
    masks = d["masks"]
    states = [state]
    contact = []
    for k in range(u.size(1)):
        r = m.contact_dynamics(
            states[-1], u[:, k], contact_mask=masks[:, k], contact_positions=d["anchors"][:, k]
        )
        contact.append(r)
        v = states[-1][:, 19:] + d["dt"] * r.acceleration
        states.append(m.manifold.integrate(states[-1], torch.cat((v, r.acceleration), 1) * d["dt"]))
    rollout = torch.stack(states, 1)

    def maximum(v):
        return v.abs().flatten(1).amax(1)

    def worst(key):
        return maximum(torch.stack([getattr(c, key) for c in contact], 1))

    gap = maximum(m.manifold.diff(rollout, xs))
    f = torch.stack([c.forces_world for c in contact], 1)
    faces = (f.flatten(2) @ d["force_matrix"].T).unflatten(-1, (4, 6))
    friction = (-faces[..., :4]).masked_fill(~masks[..., None], torch.inf).flatten(1).amin(1)
    excess = (
        (faces.flatten(2) - d["force_bound"] * masks.repeat_interleave(6, -1)).flatten(1).amax(1)
    )
    z = m.foot_positions(rollout[:, 1:, :19])[..., 2]
    swing = z.masked_fill(masks, torch.inf).flatten(1).amin(1)
    torque = (u.abs() - d["torque_limits"]).flatten(1).amax(1)
    checks = dict(
        solver=ok,
        finite=torch.isfinite(u).all((1, 2)) & torch.isfinite(f).all((1, 2, 3)),
        manifold=m.manifold.is_valid(rollout).all(1),
        joints=(
            (rollout[..., 7:19] >= m.lower_limits) & (rollout[..., 7:19] <= m.upper_limits)
        ).all((1, 2)),
        force=excess <= 1e-7,
        ground=z.amin((1, 2)) >= -0.002,
        torque=torque <= 1e-7,
        swing_force=maximum(f.masked_fill(masks[..., None], 0)) <= 1e-9,
        dynamics=gap <= 1e-9,
    )
    if tensor_only:
        return torch.stack(tuple(checks.values()), 1)
    metrics = dict(
        dynamics_residual=worst("dynamics_residual"),
        contact_residual=worst("contact_residual"),
        rollout_gap=gap,
        min_swing_mm=1000 * swing,
        min_ground_mm=1000 * z.amin((1, 2)),
        friction_margin_N=friction,
        force_excess_N=excess.clamp_min(0),
        torque_excess_Nm=torque.clamp_min(0),
        peak_torque_Nm=maximum(u),
        state_error=maximum(m.manifold.diff(rollout, d["ref"])),
    )
    for key, val in metrics.items():
        assert val.shape == (len(state),), (key, val.shape, rollout.shape, z.shape)
    return [
        dict(
            row=i,
            passed=all(bool(a[i]) for a in checks.values()),
            failed=[k for k, v in checks.items() if not v[i]],
            **{k: float(v[i]) if torch.isfinite(v[i]) else None for k, v in metrics.items()},
        )
        for i in range(len(state))
    ]


def bench(fn, repeats):
    fn()
    times = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
    return out, times


def experiment(name, d, start, repeats):
    x, ref, acc, mask, anchors, warm = [d[k] for k in INPUTS]
    seed = warm if start == "warm" else torch.zeros_like(warm)
    b, h = seed.shape[:2]
    tracker = Go2WalkMPC(
        b,
        device=x.device,
        dt=d["dt"],
        force_margin=d["margin"],
        qp_iterations=d["budget"],
        compile_physics=d["compiled"],
    )
    for key in (
        "state_weight",
        "acceleration_weight",
        "force_matrix",
        "force_bound",
        "torque_limits",
    ):
        obj = tracker if hasattr(tracker, key) else tracker.constraints
        torch.testing.assert_close(getattr(obj, key), d[key], rtol=0, atol=0)
    sqp, fddp = shooting(d, seed, 4)
    for method in range(5):
        if method < 2:
            graph = ContactPreviewGraph(tracker, h, correction=method * 2)
            graph.solver.diagnostics = {}
            graph.compute(x, ref, acc, mask, anchors)

            def local():
                graph.warm.copy_(seed)
                return graph.compute(x, ref, acc, mask, anchors)

            (action, r), times = bench(local, repeats)
            if start == "warm" and method == d.get("correction", 0):
                for key, v in zip(
                    OUTPUTS, (r.status, r.usable, r.iterations, graph.forces, action)
                ):
                    torch.testing.assert_close(d[key], v, rtol=0, atol=0)
            diag = graph.solver.diagnostics
            xs, u, ok = diag["xs"], diag["u"], r.usable
            details = dict(status=r.status.tolist(), qp_ok=diag["qp_ok"].tolist())
        elif method < 4:
            r, times = bench(
                lambda: sqp.solve(x, fddp().us, iterations=1 if method == 2 else 4), repeats
            )
            xs, u, ok = r.xs, r.us, r.feasible
            details = dict(
                steps=r.accepted_steps.tolist(),
                restored=sqp.stats["restored"].tolist(),
                qp_failures=sqp.stats["qp_failures"].tolist(),
            )
        else:
            r, times = bench(fddp, repeats)
            xs, u, ok = r.xs, r.us, r.accepted
            details = dict(accepted=ok.tolist(), alpha=r.alpha.tolist())
        details["delta_seed_Nm"] = (u - seed).abs().flatten(1).amax(1).tolist()
        rows = audit(d, tracker.model, xs, u, ok)
        print(
            name,
            start,
            method,
            round(statistics.median(times), 1),
            [s["failed"] for s in rows],
            details,
            flush=True,
        )
        yield dict(
            snapshot=name,
            start=start,
            method=method,
            sha256=d["sha256"],
            times_ms=times,
            median_ms=statistics.median(times),
            details=details,
            rows=rows,
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        load_frozen(tmp)
        report = dict(pin=PIN, torch=torch.__version__, gpu=torch.cuda.get_device_name(), runs=[])
        for name, d in snapshots():
            for start in ("warm", "cold"):
                for row in experiment(name, d, start, args.repeats):
                    report["runs"].append(row)
                    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
