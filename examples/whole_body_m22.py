"""Four independent G4 plants. Measured planning duration in virtual plant time."""

import json
import multiprocessing as mp
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from go2_z1_hive import NIN, cluster
from whole_body_m21 import base, design


def cases():
    a = [t[0] for t in design(Path()) if t[1:4] == (200, 5, 1)]
    return a + [a[0]]


class Restart(BaseException):
    pass


def plant(i, c, pipe, out, stress, serial):
    import go2_z1_b92f2e_capture as capture
    import torch
    from go2_z1_b81_analysis import force_metrics

    from crocoddyl_batched_mpc.controllers import async_cpu

    orig = capture.p.ScheduledWWorker
    episode = capture.p.run_async_cpu_episode
    targets = base.schedule("phased")
    limits = {}
    events = []

    def sim(robot, *args, **kw):
        limits["tau"] = robot.torque_limits
        kw["settings"] = replace(kw["settings"], replan_period=0.2 - 1e-9)
        kw["wall_settings"] = async_cpu.WallCPUSettings(control_period=0.01)
        return episode(robot, *args, **kw)

    def factory(*args, **kw):
        kw["execution"].costs["after_solve"] = 0.003
        w = orig(*args, **kw)
        submit = w.submit

        def send(req):
            seq = req.sequence
            snap = req.snapshot
            t = snap.time
            if stress and i == 0 and epoch == 1 and seq == 9:
                raise Restart
            ack = req.acknowledged_sequence
            cap = 1 if ack == seq - 1 else 2
            pipe.send(
                np.r_[
                    epoch,
                    seq,
                    ack,
                    cap,
                    t,
                    snap.state,
                    snap.previous_torque,
                    targets[min(15, int((t + 1e-8) / 0.5))],
                ]
            )
            from crocoddyl_batched_mpc.controllers.rolling_whole_body_cpu import preview_window

            engine = w.engine
            if serial:
                y, start = pipe.recv()
            window = preview_window(engine.robot, engine.common, t, engine.planner.settings)
            if not serial:
                y, start = pipe.recv()

            def export(request):
                plan = SimpleNamespace(
                    times=np.arange(25) * 0.05,
                    diagnostics=dict(accepted_for_task=bool(y[2])),
                    mpc=SimpleNamespace(
                        usable=[bool(y[2])],
                        xs=torch.from_numpy(y[7:1232].reshape(1, 25, 49)),
                        us=torch.from_numpy(y[1232:1664].reshape(1, 24, 18)),
                    ),
                    forces_world=y[1664:1964].reshape(25, 4, 3),
                    accelerations=y[1964:-1].reshape(25, 24),
                    converged=bool(y[-1]),
                )
                packet = engine.exporter.export(
                    plan, window, sequence=seq, initial_state=snap.state
                )
                return packet, dict(iterations=int(y[3]), seed="shift" if ack else "common")

            w.engine.solve = export
            ok = submit(req)
            result = w.pending[1]
            duration = time.perf_counter() - start
            injected = stress and i == 1 and seq == 11
            if injected:
                duration += 0.22
            late = duration > 0.2 and seq > 1
            if late:
                result.update(packet=None, error="deadline")
            result["completed_at"] = req.sent_at + (0.001 if seq == 1 else min(0.199, duration))
            events.append(
                dict(
                    epoch=epoch,
                    seq=seq,
                    ack=ack,
                    cap=5 if seq == 1 else cap,
                    ms=1000 * duration,
                    injected=injected,
                    late=late,
                    error=result.get("error"),
                    tcp=y[5],
                    valid=bool(y[2]),
                )
            )
            return ok

        w.submit = send
        return w

    path = out / str(i)
    path.mkdir(parents=True, exist_ok=True)
    for epoch in (1, 2):
        try:
            with patch.object(capture.p, "run_async_cpu_episode", sim):
                capture.play(c, 5, path, factory)
            break
        except Restart:
            continue
    stem = next(path.glob("BC*.json"))
    log = json.loads(stem.read_text())
    with np.load(stem.with_suffix(".npz")) as z:
        margin = force_metrics(z["forces"], z["t"])["margin_N"]
        j3 = float(limits["tau"][-4] - abs(z["tau"][:, -4]).max())
    row = dict(
        i=i,
        case=c["name"],
        ok=log["complete"],
        strict=bool(log["complete"] and min(margin, j3) >= 3),
        margin=margin,
        j3=j3,
        tcp=1000 * log["original_task_tcp_peak_m"],
        accepted=log["accepted"],
        events=events,
    )
    (path / "summary.json").write_text(json.dumps(row, allow_nan=False))
    print(i, row["ok"], row["accepted"], row["tcp"], events[:1], flush=True)
    pipe.send(None)


def run(out, stress, train=False, serial=False):
    ctx = mp.get_context("fork")
    pipes = []
    children = []
    jobs = cases()
    try:
        for i, c in enumerate(jobs):
            a, b = ctx.Pipe()
            p = ctx.Process(target=plant, args=(i, c, b, out, stress, serial))
            p.start()
            b.close()
            pipes.append(a)
            children.append(p)
        with cluster(jobs) as server:
            if train:
                from whole_body_m22_sac import Online

                learner = Online(jobs, out)
            active = set(range(4))
            while active:
                rows = np.zeros((4, NIN))
                for i in sorted(active):
                    if not pipes[i].poll(55):
                        raise TimeoutError(i)
                    r = pipes[i].recv()
                    if r is None:
                        active.remove(i)
                    else:
                        rows[i] = r
                if not active:
                    break
                if train:
                    learner.act(rows)
                start = time.perf_counter()
                y = server.batch(rows, False)
                if train:
                    learner.result(rows, y, (time.perf_counter() - start) * 1000)
                for i in active:
                    pipes[i].send((y[i], start))
                if rows[0, 1] % 10 == 1:
                    print(rows[:, :2].T, round(time.perf_counter() - start, 3), flush=True)
            if train:
                learner.save()
        for p in children:
            p.join(12)
            if p.exitcode != 0:
                raise RuntimeError("plant")
    finally:
        for p in children:
            if p.is_alive():
                p.terminate()
            p.join()


if __name__ == "__main__":
    import torch

    torch.set_num_threads(1)
    run(Path(sys.argv[1]), "stress" in sys.argv, "train" in sys.argv, "serial" in sys.argv)
