"""Freeze both original and full-feedback first rejections without importing teacher data."""

import sys, json, os, tempfile, traceback
from dataclasses import fields
from pathlib import Path
from unittest.mock import patch
import numpy as np
from go2_z1_b92f2d import OLD, HERE, p, driver, torch, read, sha, project

D = OLD.with_name("go2_z1_b92f2d_2026-12-18_closed_loop")
B = OLD.with_name("go2_z1_b92f2b_2026-12-18")
HIST = {"E0": (B, "shift"), "E1": (D, "shift_only")}


def setup():
    torch.set_num_threads(1)
    cfg = read(OLD / "config.json")
    protocol = p.verify(p.load_go2_arm())
    for k in ("baseline", "manifest", "settings", "versions", "model"):
        if json.loads(json.dumps(protocol[k])) != cfg["protocol"][k]:
            raise ValueError(k)
    for f, h in cfg["scripts"].items():
        if sha(HERE / f) != h:
            raise ValueError(f)
    return cfg["jobs"]


def workers(tasks, fn):
    pool = {}
    failed = []
    for args in tasks:
        while len(pool) >= 3:
            pid, status = os.wait()
            task = pool.pop(pid)
            if status:
                failed.append(task)
        pid = os.fork()
        if not pid:
            try:
                fn(*args)
            except BaseException:
                traceback.print_exc()
                os._exit(1)
            os._exit(0)
        pool[pid] = args
    for pid, args in pool.items():
        if os.waitpid(pid, 0)[1]:
            failed.append(args)
    if failed:
        raise RuntimeError(f"{len(failed)} incomplete jobs; resume with same command")


def robot_task(c):
    robot = p.load_go2_arm()
    task = driver.loaded.reach(robot, c["d"] / 1000)
    if (
        p.model_identity(robot) != c["expected"]["model"]
        or p.digest(task.nominal_states.tobytes()) != c["expected"]["prior"]
    ):
        raise ValueError("model")
    return robot, task


def play(c, cap, out, factory):
    x, y, h, pitch, roll = c["actions"]["scaled"]
    with driver.loaded.payload(c["kg"], (0.0, c["dy"] / 1000, 0)):
        robot, task = robot_task(c)
        with patch.object(p, "ScheduledWWorker", factory):
            driver.episode(
                robot,
                task,
                "BC",
                x,
                "shift",
                cap,
                out,
                lateral_mm=y,
                height_mm=h,
                pitch_deg=pitch,
                roll_deg=roll,
                record_events=True,
            )


class Stop(BaseException):
    pass


def source(c, h, k):
    folder, mode = HIST[h]
    return folder / c["name"] / mode / f"BC_{c['actions']['scaled'][0]}_shift_{k}.json"


def capture(c, h, k, path):
    file = source(c, h, k)
    r = read(file)
    idx = next(i for i, e in enumerate(r["deliveries"]) if not e["accepted"])
    with np.load(file.with_suffix(".npz")) as z:
        q = z["q"][np.searchsorted(z["t"], idx * 0.5 - 1e-8)]
    worker = p.ScheduledWWorker
    snap = {}

    def factory(*args, **kw):
        w = worker(*args, **kw)
        pl = w.engine.planner
        solve = pl.solve
        i = 0

        def hook(ref, prev, **opts):
            nonlocal i
            x, u = opts["initial_guess"]
            state = opts["initial_state"]
            plan = r["plans"][i]
            if i == idx:
                np.testing.assert_allclose(q, state[:25], atol=1e-10, rtol=0)
                cache = w.engine.cached
                assert cache[0] == idx and plan["cut"] == 14
                snap.update(
                    state=state,
                    previous=prev,
                    initial=pl.initial_state,
                    anchors=pl.anchors,
                    base=pl.base_anchor,
                    shift_x=x,
                    shift_u=u,
                    time=plan["t"],
                    seq=i + 1,
                    cut=plan["cut"],
                    cached=cache[0],
                    cap=k,
                    **{f.name: getattr(ref, f.name) for f in fields(ref)},
                )
                raise Stop()
            if h == "E1" and i:
                problem = pl.build_problem(ref, prev, initial_state=state)
                opts["initial_guess"] = project(pl, problem, x, u, True)
            res = solve(ref, prev, **opts)
            np.testing.assert_allclose(
                res.diagnostics["max_dynamics_gap"], plan["gap"], atol=1e-10, rtol=0
            )
            assert res.diagnostics["accepted_for_task"]
            i += 1
            return res

        pl.solve = hook
        return w

    with tempfile.TemporaryDirectory() as tmp:
        try:
            play(c, k, Path(tmp), factory)
        except Stop:
            pass
    if not snap or not all(np.isfinite(a).all() for a in snap.values()):
        raise ValueError("snapshot")
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **snap)
    temp.replace(path)
    print(path.name, idx + 1, flush=True)


def jobs(root, cases):
    return [
        (c, h, k, root / f"{c['name']}_{h}_{k}.npz")
        for c in cases
        for h in HIST
        for k in (5, 10)
    ]


def lock(path, data):
    if path.exists() and read(path) != data:
        raise ValueError(path)
    path.write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    root.mkdir(exist_ok=True, parents=True)
    batch = jobs(root, setup())
    lock(
        root / "source.json",
        dict(
            config=sha(OLD / "config.json"),
            scripts={
                f: sha(HERE / f)
                for f in ["go2_z1_b92f2c.py", "go2_z1_b92f2d.py", Path(__file__).name]
            },
            inputs={path.name: sha(source(c, h, k)) for c, h, k, path in batch},
        ),
    )
    workers([t for t in batch if not t[-1].exists()], capture)
    lock(root / "snapshots.json", {path.name: sha(path) for c, h, k, path in batch})
