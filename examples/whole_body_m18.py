"""M1.8 isolated G4 experiments. Payload changes affect only the simulated plant."""

import json
import sys
import traceback
from itertools import product
from pathlib import Path
from unittest.mock import patch

import whole_body_m17 as m

ERRORS = (-500, -250, -100, -50, 0, 50, 100, 250, 500)


def design(mode, jobs, root):
    group = [c for c in jobs if c["name"] in m.base.cases() and c["dy"] == 0]
    if mode == "paired":
        return [t for part in ("estimate", "oracle") for t in design(part, jobs, root)]
    if mode == "synced":
        return [
            (c, f"{kind}_{delta}_synced", root / c["name"] / f"{kind}_{delta}_synced")
            for kind, delta, c in product(("bias", "step"), (-500, -250, 250, 500), group)
        ]
    if mode in ("scan", "estimate", "oracle"):
        return [
            (c, f"{kind}_{delta}_{mode}", root / c["name"] / f"{kind}_{delta}_{mode}")
            for kind, delta, c in product(("bias", "step"), ERRORS, group)
            if mode != "oracle" or delta in (-250, 250)
        ]
    return spatial_design(mode, root)


def inject(stack, c, kind, capture):

    from crocoddyl_batched_mpc.controllers import async_cpu

    with capture.driver.loaded.payload(c["kg"] + c["delta"], c.get("plant_offset", (0, 0, 0))):
        real = capture.p.load_go2_arm()
    plant = async_cpu.AsyncCPUPlant
    estimator = None
    if c["method"] != "scan":
        estimator = setup_estimator(stack, capture, c)

    class Changed(plant):
        def __init__(self, model, *args, **kwargs):
            super().__init__(model, *args, **kwargs)
            self.other = plant(real, *args, **kwargs)
            self.elapsed = 0.0

        def step(self, q, v, torques, **kwargs):
            active = kind == "bias" or self.elapsed >= 3.5 - 1e-9
            self.other.dt = self.dt
            current = self.other if active else self
            result = plant.step(current, q, v, torques, **kwargs)
            if estimator is not None:
                estimator(self.elapsed, q, v, torques, result.v, self.dt)
            self.elapsed += self.dt
            return result

    stack.enter_context(patch.object(async_cpu, "AsyncCPUPlant", Changed))


def run(task):
    c, label, out = task
    if "goal" in c:
        return run_space(c, label, out)
    kind, delta, method = label.split("_")
    c = dict(c, delta=int(delta) / 1000, method=method, trace=[], kind=kind)
    try:
        with patch.object(m, "perturb", inject):
            ok = m.experiment(c, label, out)
        if c["trace"]:
            (out / "estimate.json").write_text(json.dumps(c["trace"], allow_nan=False))
        return ok
    except Exception:
        traceback.print_exc()
        return False


def main(root, workers, mode):
    with patch.object(m, "plan", design), patch.object(m, "run", run):
        m.main(root, workers, mode)


def update(estimate, regressor, residual, gain=0.35):
    """Normalized scalar mass residual, limited to +/- 0.75 kg."""
    import numpy as np

    scale = regressor @ regressor
    if scale < 1e-6:
        return estimate
    raw = regressor @ residual / scale
    return float(np.clip(estimate + gain * (raw - estimate), -0.75, 0.75))


def setup_estimator(stack, capture, c):
    import numpy as np
    import pinocchio as pin

    from crocoddyl_batched_mpc.controllers import async_cpu

    # Build a separate unit-load regressor outside the trial-specific payload patch.
    # Match the frozen generator's offset serialization, including float zeros.
    offset = (0.0, c["dy"] / 1000, 0)
    with capture.driver.loaded.payload(c["kg"], offset):
        nominal = capture.p.load_go2_arm()
        control = capture.p.load_go2_arm()
    with capture.driver.loaded.payload(c["kg"] + 1.0, offset):
        unit = capture.p.load_go2_arm()
    data = [r.model.createData() for r in (nominal, unit)]
    indices = nominal.v_indices[-6:]
    params = []
    for i in range(1, nominal.model.njoints):
        p = nominal.model.inertias[i].toDynamicParameters()
        diff = unit.model.inertias[i].toDynamicParameters() - p
        if np.linalg.norm(diff) > 1e-10:
            params.append((i, p, diff))
    if not params:
        raise ValueError("unit regressor")
    moment = c.get("moment")
    if moment is not None:
        moment.prepare(capture, nominal, indices, params)

    class Compensated(async_cpu.WholeBodyQP):
        def _quantities(self, q, v):
            # Keep the nominal guidance ID. Only WBC inverse dynamics and CoM change.
            with patch.object(self, "robot", control):
                return super()._quantities(q, v)

    stack.enter_context(patch.object(async_cpu, "WholeBodyQP", Compensated))
    if c["method"] == "synced":
        import go2_z1_b92f2g_window_loop as loop

        from crocoddyl_batched_mpc.controllers import async_whole_body

        exporter = async_whole_body.WholeBodyGuidanceExporter

        def compatible(robot):
            if robot.urdf_xml != control.urdf_xml:
                raise ValueError("different nominal model")
            return exporter(control)

        stack.enter_context(patch.object(async_whole_body, "WholeBodyGuidanceExporter", compatible))
        original = loop.decide

        def replan(pl, solve, *args, **kwargs):
            # Rebuild the native action models with the most recent completed update.
            refreshed = type(pl)(control, pl.settings, pl.initial_state)
            return original(refreshed, refreshed.solve, *args, **kwargs)

        stack.enter_context(patch.object(loop, "decide", replan))
    estimate = 0.0
    next_sample = 0.0

    def observe(t, q, v, tau, vnext, dt):
        nonlocal estimate, next_sample
        if t + 1e-9 < next_sample:
            return
        period = c.get("sample_period", 0.02)
        next_sample += period
        if c["method"] == "oracle":
            estimate = c["delta"] if c["kind"] == "bias" or t >= 3.5 - 1e-9 else 0.0
        else:
            sensor = c.get("sensor")
            if sensor is not None:
                v, vnext, tau = sensor.measure(v, vnext, tau)
            args = (
                nominal.to_native_q(q),
                nominal.to_native_v(v),
                nominal.to_native_v((vnext - v) / dt),
            )
            # Ground reaction has no arm columns. No contact-force or true mass input.
            u0, u1 = [
                pin.rnea(r.model, d, *args)[indices].copy()
                for r, d in zip((nominal, unit), data, strict=True)
            ]
            if moment is not None:
                estimate = moment.observe(args, u0, u1, tau[-6:], dt)
            elif c.get("integrate"):
                estimate = sensor.integrate(estimate, u1 - u0, tau[-6:] - u0, dt)
            else:
                estimate = update(estimate, u1 - u0, tau[-6:] - u0, c.get("gain", 0.35))
        applied = c["sensor"].deliver(estimate) if "sensor" in c else estimate
        for i, p, diff in params:
            inertia = p + applied * diff
            if moment is not None:
                inertia = moment.correct(i, inertia, applied)
            control.model.inertias[i] = pin.Inertia.FromDynamicParameters(inertia)
        c["trace"].append([float(t + dt), float(applied)])

    return observe


def spatial_design(mode, root):
    if mode == "spatial":
        return [t for part in ("curve", "expand", "ablate") for t in spatial_design(part, root)]
    if mode not in ("curve", "ablate", "expand"):
        raise ValueError(mode)
    heights = (700, 750) if mode == "expand" else (650, 800)
    radii = (500, 600, 650)
    rows = []
    for h, r, b, kg in product(heights, radii, (-30, 0, 30), (1.5, 3.5)):
        if mode == "ablate" and (h != 650 or r == 650):
            continue
        n = f"h{h}_r{r}_b{b}_m{kg}"
        scaled = [-90, 0, 30, -6, 0] if mode == "ablate" else [0] * 5
        rows.append(
            (
                dict(name=n, kg=kg, dy=0, actions={"scaled": scaled}, goal=(h, r, b)),
                mode,
                root / n / mode,
            )
        )
    return rows


def timing(t):
    """1 s rest, 3 s reach, 1 s hold, 3 s return. Zero speed and acceleration at joins."""
    import numpy as np

    u = np.clip(min(t - 1, 8 - t) / 3, 0, 1)
    return (
        u**3 * (10 - 15 * u + 6 * u * u),
        (1 if t < 5 else -1) * 10 * u * u * (1 - u) ** 2,
        60 * u * (1 - u) * (1 - 2 * u) / 9,
    )


def curve(c):
    import numpy as np
    import pinocchio as pin
    from go2_z1_b92f2e_capture import p
    from go2_z1_workspace import arm_ik

    from crocoddyl_batched_mpc.references.standing_arm import (
        CommonReference,
        Guidance,
        GuidanceSample,
        model_identity,
    )

    robot = p.load_go2_arm()
    q0 = robot.standing_configuration()
    h, r, b = c["goal"]
    target = np.array([r * np.cos(np.deg2rad(b)), r * np.sin(np.deg2rad(b)), h]) * 0.001
    lo, hi = robot.position_limits
    sols = list(arm_ik(*target, q0[2], lo[-6:], hi[-6:]))
    if not sols:
        raise ValueError("no terminal IK")
    q0[-6:] = [sols[0][0], 1.1, -1.1, 0, 0, 0]
    delta = min(sols, key=lambda u: np.linalg.norm(u - q0[-6:])) - q0[-6:]
    t = np.arange(161) * 0.05
    initial = robot.evaluate(q0)
    pose = robot.frame_pose(q0, "base")
    samples = []
    states = []
    data = robot.model.createData()
    identity = model_identity(robot)
    force = np.tile(-robot.total_mass * robot.model.gravity.linear / 4, (4, 1))
    for stamp in t:
        f, df, ddf = timing(stamp)
        q = q0.copy()
        q[-6:] += f * delta
        v = np.r_[np.zeros(18), df * delta]
        a = np.r_[np.zeros(18), ddf * delta]
        qn, vn, an = robot.to_native_q(q), robot.to_native_v(v), robot.to_native_v(a)
        pin.forwardKinematics(robot.model, data, qn, vn, an)
        pin.updateFramePlacements(robot.model, data)
        args = (robot.model, data, robot.tcp_id, pin.LOCAL_WORLD_ALIGNED)
        tcp = data.oMf[robot.tcp_id].homogeneous.copy()
        vel = pin.getFrameVelocity(*args).vector.copy()
        acc = pin.getFrameClassicalAcceleration(*args).vector.copy()
        pin.centerOfMass(robot.model, data, qn, vn, an)
        if (
            np.any(q[7:] < lo)
            or np.any(q[7:] > hi)
            or np.any(abs(v[6:]) > robot.velocity_limits)
            or np.max(abs(tcp[:3, :3] - initial.tcp_pose[:3, :3])) > 1e-8
        ):
            raise ValueError("invalid curve")
        samples.append(
            GuidanceSample(
                float(stamp),
                identity,
                "common_kinematic",
                initial.foot_positions,
                tcp,
                vel,
                acc,
                data.com[0].copy(),
                data.vcom[0].copy(),
                data.acom[0].copy(),
                pose,
                np.zeros(6),
                np.zeros(6),
                q[7:],
                v[6:],
                a[6:],
                force,
            )
        )
        states.append(np.r_[q, v])
    np.testing.assert_allclose(samples[80].tcp_pose[:3, 3], target, atol=1e-8, rtol=0)
    guidance = Guidance(t, tuple(samples), 0.0, 8.0, 0)
    return robot, CommonReference(guidance, np.stack(states), dict(method="joint_quintic"))


def run_space(c, label, out):
    with patch.object(m, "spatial_task", curve):
        return m.experiment(c, "space", out)


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
