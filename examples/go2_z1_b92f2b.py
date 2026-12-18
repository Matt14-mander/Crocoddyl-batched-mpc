"""Serial warm-start comparison. Collect all oracle horizons before replay."""

from pathlib import Path
from unittest.mock import patch
import sys, json
import numpy as np
import torch
from go2_z1_b85 import p, driver
from phase_b92f2a import plan
from phase_b92e import HERE, sha, read

OLD = HERE.parent / "docs/benchmarks/go2_z1_b92f2a_2026-12-17"
ARMS = [(m, k) for k in (5, 10) for m in ("shift", "nominal", "consistent", "teacher")]


def episode(c, folder, mode, cap):
    x, y, h, pitch, roll = c["actions"]["scaled"]
    out = folder / mode
    out.mkdir(exist_ok=True)
    teacher = mode == "teacher"
    oracle = mode == "oracle"
    if teacher:
        with np.load(folder / "teacher.npz") as f:
            bank = dict(f)
    calls = []
    worker = p.ScheduledWWorker

    def factory(*args, **kw):
        w = worker(*args, **kw)
        solve = w.engine.planner.solve

        def hook(ref, *a, **opts):
            i = len(calls)
            if teacher:
                xs = bank["xs"][i].copy()
                xs[0] = opts["initial_state"]
                opts["initial_guess"] = (xs, bank["us"][i].copy())
            result = solve(ref, *a, **opts)
            calls.append(
                (result.mpc.xs[0].numpy().copy(), result.mpc.us[0].numpy().copy())
                if oracle
                else i
            )
            return result

        w.engine.planner.solve = hook
        return w

    init = "shift" if teacher or oracle else mode
    with driver.loaded.payload(c["kg"], (0.0, c["dy"] / 1000, 0)):
        robot = p.load_go2_arm()
        task = driver.loaded.reach(robot, c["d"] / 1000)
        if (
            p.model_identity(robot) != c["expected"]["model"]
            or p.digest(task.nominal_states.tobytes()) != c["expected"]["prior"]
        ):
            raise ValueError("model or task mismatch")
        with patch.object(p, "ScheduledWWorker", factory):
            driver.episode(
                robot,
                task,
                "BC",
                x,
                init,
                cap,
                out,
                lateral_mm=y,
                height_mm=h,
                pitch_deg=pitch,
                roll_deg=roll,
                record_events=True,
            )
    stem = out / f"BC_{x}_{init}_{cap}"
    r = read(stem.with_suffix(".json"))
    times = [v["t"] for v in r["plans"]]
    if len(calls) != 16 or times != [i * 0.5 for i in range(16)]:
        raise ValueError(times)
    if oracle:
        if not r["complete"] or r["accepted"] != 16:
            raise ValueError("invalid oracle")
        with (
            np.load(OLD / c["name"] / (stem.name + ".npz")) as prev,
            np.load(stem.with_suffix(".npz")) as z,
        ):
            for k in ("q", "tau", "forces", "guidance", "t"):
                np.testing.assert_allclose(z[k], prev[k], rtol=0, atol=1e-9)
        xs, us = map(np.stack, zip(*calls))
        if not np.isfinite(xs).all() or not np.isfinite(us).all():
            raise ValueError("teacher")
        np.savez_compressed(folder / "teacher.npz", xs=xs, us=us, t=times)


def run(dest):
    torch.set_num_threads(1)
    cfg = plan()
    if cfg != read(OLD / "config.json"):
        raise ValueError("F2-A")
    for f, h in cfg["scripts"].items():
        if sha(HERE / f) != h:
            raise ValueError(f)
    protocol = p.verify(p.load_go2_arm())
    for k in ("baseline", "manifest", "settings", "versions", "model"):
        if json.loads(json.dumps(protocol[k])) != cfg["protocol"][k]:
            raise ValueError(k)
    dest.mkdir(parents=True)
    lock = {
        "script": sha(Path(__file__)),
        "source": sha(OLD / "config.json"),
        "teachers": {},
        "orders": {},
    }
    for i, c in enumerate(cfg["jobs"]):
        n = c["name"]
        folder = dest / n
        folder.mkdir()
        episode(c, folder, "oracle", 50)
        lock["teachers"][n] = sha(folder / "teacher.npz")
        j = (i * 3) % len(ARMS)
        lock["orders"][n] = ARMS[j:] + ARMS[:j]
    (dest / "lock.json").write_text(json.dumps(lock, indent=2))
    for c in cfg["jobs"]:
        n = c["name"]
        for mode, cap in lock["orders"][n]:
            if sha(dest / n / "teacher.npz") != lock["teachers"][n]:
                raise ValueError(n)
            episode(c, dest / n, mode, cap)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
