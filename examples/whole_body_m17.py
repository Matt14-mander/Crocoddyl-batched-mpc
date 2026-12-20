"""M1.7 paired native G4 trials, isolated low-priority fork pool."""

import multiprocessing as mp
import sys
from pathlib import Path

import whole_body_m16 as base


def run(task):
    c, label, out = task
    if label in ("deep", "phased"):
        return base.run((c, 5, label, out))
    return experiment(c, label, out)


def main(root, workers, mode):
    from go2_z1_b92f2h1 import configuration

    jobs = configuration()["jobs"]
    if mode == "regression":
        tasks = [(c, label, root / c["name"] / label) for c in jobs for label in ("deep", "phased")]
    else:
        tasks = plan(mode, jobs, root)
    print("start", len(tasks), flush=True)
    with mp.get_context("fork").Pool(workers) as pool:
        failed = 0
        for i, ok in enumerate(pool.imap_unordered(run, tasks), 1):
            failed += not ok
            if i % 10 == 0 or i == len(tasks):
                print(i, failed, flush=True)
    if failed:
        raise RuntimeError(f"{failed} failed")


def plan(mode, jobs, root):
    from itertools import product

    if mode == "extra":
        return [t for part in ("feedback", "advance", "space") for t in plan(part, jobs, root)]
    hard = [c for c in jobs if c["name"] in base.cases()]
    if mode == "stress":
        return [
            (c, label, root / c["name"] / label)
            for c in hard
            if c["dy"] == 0
            for kind in ("bias", "step", "push")
            for policy in ("low", "high", "adaptive")
            for label in [kind + "_" + policy]
        ]
    if mode == "feedback":
        return [
            (c, label, root / c["name"] / label) for c in hard for label in ("adaptive", "clock")
        ]
    if mode == "advance":
        return [
            (c, label, root / c["name"] / label)
            for c in hard
            if c["d"] == 270 and c["kg"] == 3.5
            for label in ("fast20", "fast25", "early25")
        ]
    if mode == "weighted":
        return [
            (dict(c, weighted=True), "weighted", root / c["name"] / "weighted")
            for part in ("space", "bridge")
            for c, _, _ in plan(part, jobs, root)
            if c["goal"][0] == 650 and c["goal"][1] <= 600
        ]
    if mode in ("space", "bridge"):
        tasks = []
        for h, r, b, m in product(
            (650, 800), (600,) if mode == "bridge" else (500, 650), (-30, 0, 30), (1.5, 3.5)
        ):
            name = f"h{h}_r{r}_b{b}_m{m}"
            c = dict(name=name, kg=m, dy=0, actions={"scaled": [-90, 0, 30, -6, 0]}, goal=(h, r, b))
            tasks.append((c, "space", root / name / "space"))
        return tasks
    raise ValueError(mode)


def budget(label, i, previous, ack):
    label = label.split("_")[-1]
    if label == "low":
        return 2
    if label == "clock":
        return 5 if 6 <= i < 12 else 2
    if label != "adaptive":
        return 5
    if previous is None:
        return 2
    risk = (
        not ack
        or previous["margin"] < 3
        or previous["tcp"] > 2
        or previous["repair"]
        or previous["qp_failed"]
        or previous["retained"]
    )
    return 5 if risk else 2


def path_for(label):
    path = base.schedule("phased")
    if label in ("fast20", "fast25", "early25"):
        x = -10 if label == "early25" else 0
        for i, row in enumerate(path):
            target = -float(label[-2:]) if i < 10 else (-10 if i < 13 else 0)
            x += max(-5, min(5, target - x))
            row[0] = x
    return path


def spatial_task(c):
    import numpy as np
    from go2_z1_b92f2e_capture import driver, p

    robot = p.load_go2_arm()
    h, r, b = c["goal"]
    theta = np.deg2rad(b)
    xyz = np.array([r * np.cos(theta), r * np.sin(theta), h]) * 0.001
    q = robot.standing_configuration()
    q[19:] = [np.arctan2(xyz[1], xyz[0] - 0.05), 1.1, -1.1, 0, 0, 0]
    pose = robot.evaluate(q).tcp_pose
    t = np.arange(161) * 0.05
    poses, vel, acc = driver.loaded.reach_task(t[:61], pose, xyz - pose[:3, 3])

    def extend(v, sign=1):
        return np.concatenate(
            [np.repeat(v[:1], 20, 0), v, np.repeat(v[-1:], 20, 0), sign * v[-2::-1]]
        )

    task = driver.loaded.StandingArmReferenceGenerator(
        robot,
        allow_base_rotation=True,
        motion_weights=np.r_[np.full(18, 100.0), np.ones(6)] if c.get("weighted") else None,
        base_translation_bound=(0.075, 0.06, 0.045),
        base_rotation_bound=0.23,
        max_iterations=160,
    ).generate(q, t, extend(poses), extend(vel, -1), extend(acc))
    np.testing.assert_allclose(task.guidance.samples[80].tcp_pose[:3, 3], xyz, atol=1e-7)
    return robot, task


def perturb(stack, c, kind, capture):
    from unittest.mock import patch

    import numpy as np

    from crocoddyl_batched_mpc.controllers import async_cpu

    if kind == "push":
        fn = capture.p.run_async_cpu_episode

        def wrapped(*a, **kw):
            return fn(
                *a,
                external_wrench=lambda t: np.array(
                    [0.0, 5.0 * (3.4 <= t < 3.8), 0.0, 0.0, 0.0, 0.0]
                ),
                **kw,
            )

        stack.enter_context(patch.object(capture.p, "run_async_cpu_episode", wrapped))
        return
    with capture.driver.loaded.payload(c["kg"] + 0.25):
        real = capture.p.load_go2_arm()
    plant = async_cpu.AsyncCPUPlant

    class Changed(plant):
        def __init__(self, model, *args, **kwargs):
            super().__init__(model, *args, **kwargs)
            self.other = plant(real, *args, **kwargs)
            self.elapsed = 0.0

        def step(self, *args, **kwargs):
            active = kind == "bias" or self.elapsed >= 3.5 - 1e-9
            self.elapsed += self.dt
            self.other.dt = self.dt
            if active:
                return self.other.step(*args, **kwargs)
            return super().step(*args, **kwargs)

    stack.enter_context(patch.object(async_cpu, "AsyncCPUPlant", Changed))


def experiment(c, label, out):
    import json
    import traceback
    from contextlib import ExitStack
    from dataclasses import replace
    from unittest.mock import patch

    import go2_z1_b92f2e_capture as capture
    import go2_z1_b92f2g_window_loop as loop
    import numpy as np
    from go2_z1_b92f2h1 import execute

    path = path_for(label)
    events = []
    request = None
    original = loop.decide
    submit = loop.p.ScheduledWWorker.submit

    def send(worker, req):
        nonlocal request
        request = req
        return submit(worker, req)

    def decide(pl, solve, mode, cut, ref, prev, **kw):
        i = len(events)
        if request.sequence != i + 1 or abs(request.snapshot.time - i * 0.5) > 1e-8:
            raise ValueError("time")
        ack = request.acknowledged_sequence == i
        cap = budget(label, i, events[-1] if events else None, ack)
        ref = base.env.adjust(ref, i * 0.5, np.array(path[i]), capture.driver)
        with patch.object(pl, "settings", replace(pl.settings, max_iterations=cap)):
            result, log = original(pl, solve, mode, cut, ref, prev, **kw)
        if not 1 <= log["iterations"] <= cap:
            raise ValueError("iterations")
        events.append(
            dict(
                seq=i + 1,
                cap=cap,
                ack=bool(ack),
                iters=log["iterations"],
                margin=log["final"]["margin_N"],
                tcp=log["final"]["tcp_mm"],
                qp_failed=log["qp_failed"] + log["post_failed"],
                repair=log["repaired"],
                retained=log["retained"],
                converged=bool(result.converged),
            )
        )
        return result, log

    out.mkdir(parents=True, exist_ok=True)
    try:
        with ExitStack() as stack:
            stack.enter_context(patch.object(loop.p.ScheduledWWorker, "submit", send))
            stack.enter_context(patch.object(loop, "decide", decide))
            if label in ("space", "weighted"):
                stack.enter_context(patch.object(capture, "robot_task", spatial_task))
            if "_" in label:
                perturb(stack, c, label.split("_")[0], capture)
            execute(c, "G4", 5, out)
        metrics = base.audit_run(c, 5, "phased", out)
        data = json.loads(next(out.glob("BC*.json")).read_text())
        for i, (e, d) in enumerate(zip(events, data["deliveries"], strict=True)):
            if abs(d["completed_at"] - 0.5 * i - 0.25) > 1e-8 or (
                i and e["ack"] != events[i - 1]["accepted"]
            ):
                raise ValueError("delivery")
            e.update(accepted=bool(d["accepted"]))
        metrics.update(
            label=label,
            path=path,
            events=events,
            budget=sum(e["cap"] for e in events),
            cap=sum(e["iters"] == e["cap"] for e in events),
        )
        (out / "metrics.json").write_text(json.dumps(metrics, allow_nan=False))
        return True
    except Exception as err:
        (out / "error.txt").write_text(traceback.format_exc())
        print(out, type(err).__name__, str(err)[:250], flush=True)
        if label in ("space", "weighted") and isinstance(err, ValueError):
            logs = list(out.glob("BC*.json"))
            if str(err).startswith("kinematic reference rejected at knot") or (
                logs and json.loads(logs[0].read_text())["termination"]
            ):
                return True
        return False


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
