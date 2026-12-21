"""Paired PhysX trials with held-out measured states for common scoring."""

import sys
from pathlib import Path

import numpy as np
from whole_body_m22_bridge import get, limits, put

MODES = ("fixed", "ol", "clp", "rolling")


def feedback(ctrl, x, bootstrap):
    from go2_rolling import Kinematics

    if bootstrap:
        ctrl.motion = Kinematics(ctrl.robot)
        ctrl.origin = ctrl.robot.evaluate(ctrl.common.nominal_states[0, :25]).foot_positions.copy()
        ctrl.planner.anchors = ctrl.origin.copy()
    mode = ctrl.case["m23"]
    if mode == "rolling":
        f = ctrl.motion.update(x)
        ctrl.planner.anchors = ctrl.origin + f.delta
        return f.project(x)
    if mode == "fixed" or bootstrap:
        return x
    if ctrl.confirmed is None:
        raise ValueError("no previous plan")
    # Four nodes per dispatch. Keep measured torque memory in every group.
    pred = ctrl.confirmed[2].mpc.xs[0, 4].numpy().copy()
    if mode == "ol":
        return pred
    if mode == "clp":
        pred[3:25] = x[3:25]
        pred[28:] = x[28:]
        return pred
    raise ValueError(mode)


def serve(out, cap):
    import torch
    from whole_body_m22 import base, cases, cluster

    torch.set_num_threads(1)
    jobs = [dict(cases()[0], m23=m) for m in MODES]
    path = base.schedule("phased")
    get(out / "x0.npy", 180)
    with cluster(jobs) as server:
        for k in range(53):
            rows = get(out / f"x{k}.npy")
            rows[:, 72:] = path[min(15, 2 * k // 5)]
            rows[:, 3] = cap
            y = server.batch(rows, k == 0)
            put(out / f"y{k}.npy", y)
            print(k, y[:, 2].astype(int), np.round(y[:, 5], 2), flush=True)
            if not y[:, 2].any():
                break
        get(out / "done.npy")
    print("Hive closed", flush=True)


def sensors(bot):
    names = list(bot.body_names)
    paths = bot.root_physx_view.link_paths
    result = []
    for leg in ("FL", "FR", "RL", "RR"):
        link = leg + "_foot" if leg + "_foot" in names else leg + "_calf"
        idx = names.index(link)
        targets = [p[idx] for p in paths]
        print("contact paths", targets, flush=True)
        view = bot._physics_sim_view.create_rigid_contact_view(
            targets,
            filter_patterns=[["/World/ground/geometry/mesh"] for _ in targets],
            max_contact_data_count=32 * len(targets),
        )
        if view.sensor_count != len(targets):
            raise ValueError(targets)
        result.append(view)
    return result


def read_forces(view):
    normal = view.get_net_contact_forces(dt=0.002).numpy().copy()
    f, _, counts, starts = view.get_friction_data(0.002)
    f = f.numpy().reshape(-1, 3)
    for i, (count, start) in enumerate(
        zip(counts.numpy().ravel(), starts.numpy().ravel(), strict=True)
    ):
        if count:
            normal[i, :2] = f[start : start + count, :2].sum(axis=0)
    return normal


def run(out, state, tick, u0, bot):
    import torch

    if (out / "x0.npy").exists():
        raise ValueError("use fresh directory")
    try:
        views = sensors(bot)
    except Exception as exc:
        print("sensor unavailable", repr(exc), flush=True)
        views = []
    u = u0.repeat(4, 1)
    kp = torch.tensor([180.0] * 16 + [50.0, 12.0])
    kd = torch.tensor([6.0] * 16 + [1.2, 0.15])
    bound = limits()
    alive = np.ones(4, dtype=bool)
    samples = [state().copy()]
    forces = []
    applied = []
    attempts = []

    def publish_post(k, active, ok):
        x = samples[-1]
        failed = active & (~ok | (x[:, 2] < 0.22) | (np.linalg.norm(x[:, 3:5], axis=1) > 0.2))
        post = np.column_stack(
            (
                failed,
                np.ones(4),
                active * (k + 2),
                ok * (k + 1),
                np.ones(4),
                np.full(4, min(10.5, 0.2 * (k + 1))),
                x,
                u.numpy(),
                np.zeros((4, 5)),
            )
        )
        put(out / f"post{k}.npy", post)
        alive[failed] = False

    for k in range(53):
        rows = np.column_stack(
            (
                np.ones(4),
                alive * (k + 1),
                alive * k,
                np.ones(4),
                np.full(4, 0.2 * k),
                samples[-1],
                u.numpy(),
                np.zeros((4, 5)),
            )
        )
        put(out / f"x{k}.npy", rows)
        y = get(out / f"y{k}.npy")
        pilot = (out / "pilot.flag").exists()
        np.testing.assert_array_equal(y[:, :2], rows[:, :2])
        ok = y[:, 2].astype(bool)
        attempts.append(np.where(alive, ok.astype(int), -1))
        active = alive.copy()
        alive &= ok
        print("tick", k, alive, flush=True)
        if not alive.any():
            if pilot:
                publish_post(k, active, ok)
            break
        xs = torch.tensor(y[:, 7:1232].reshape(4, 25, 49), dtype=torch.float32)
        us = torch.tensor(y[:, 1232:1664].reshape(4, 24, 18), dtype=torch.float32)
        for j in range(100 if k < 52 else 50):
            m = j // 25
            target = torch.lerp(xs[:, m], xs[:, m + 1], (j % 25) / 25)
            actual = torch.from_numpy(samples[-1]).float()
            u = (
                us[:, m]
                + kp * (target[:, 7:25] - actual[:, 7:25])
                + kd * (target[:, 31:] - actual[:, 31:])
            )
            u[~alive] = 0
            u = u.clamp(-bound, bound)
            tick(u)
            samples.append(state().copy())
            applied.append(u.numpy().copy())
            if views:
                forces.append(np.stack([read_forces(v) for v in views], axis=1))
        if not np.isfinite(samples[-1][alive]).all():
            raise FloatingPointError("state")
        if pilot:
            publish_post(k, active, ok)
            if not alive.any():
                break
    if views:
        print("max tangential force", np.abs(np.array(forces)[..., 0:2]).max(), flush=True)
    np.savez(out / "trace.npz", x=samples, u=applied, forces=forces, attempts=attempts)
    put(out / "done.npy", np.ones(1))


if __name__ == "__main__":
    serve(Path(sys.argv[1]), int(sys.argv[2]))
