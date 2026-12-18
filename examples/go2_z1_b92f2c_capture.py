"""Capture request eight before the solve, on both closed-loop histories."""

import json, sys, tempfile
from dataclasses import fields
from pathlib import Path
from unittest.mock import patch
import numpy as np
from go2_z1_b92f2b import p, driver, torch, plan, sha, read
from phase_b92e import HERE

B = HERE.parent / "docs/benchmarks/go2_z1_b92f2b_2026-12-18"


class Captured(BaseException):
    pass


def capture(c, history, output):
    name = c["name"]
    cap = 50 if history == "oracle" else 5
    x, y, h, pitch, roll = c["actions"]["scaled"]
    src = B / name
    file = src / "teacher.npz"
    if sha(file) != read(B / "lock.json")["teachers"][name]:
        raise ValueError(name)
    with np.load(file) as a:
        xs, us = a["xs"], a["us"]
    stem = src / history / f"BC_{x}_shift_{cap}"
    prev = read(stem.with_suffix(".json"))["plans"]
    with np.load(stem.with_suffix(".npz")) as a:
        q = a["q"][np.searchsorted(a["t"], 3.5 - 1e-8)]
    worker = p.ScheduledWWorker
    frozen = {}

    def factory(*args, **kw):
        w = worker(*args, **kw)
        pl = w.engine.planner
        solve = pl.solve
        index = 0

        def hook(ref, torque, **opts):
            nonlocal index
            i = index
            index += 1
            state = opts["initial_state"]
            if i == 7:
                np.testing.assert_allclose(state[:25], q, atol=1e-10, rtol=0)
                if history == "oracle":
                    np.testing.assert_allclose(state, xs[i, 0], atol=1e-10, rtol=0)
                frozen.update(
                    state=state,
                    previous=torque,
                    initial=pl.initial_state,
                    anchors=pl.anchors,
                    base=pl.base_anchor,
                    shift_x=opts["initial_guess"][0],
                    shift_u=opts["initial_guess"][1],
                    teacher_x=xs[i],
                    teacher_u=us[i],
                    time=np.array(prev[i]["t"]),
                    **{k.name: getattr(ref, k.name) for k in fields(ref)},
                )
                raise Captured()
            if history == "teacher":
                seed = xs[i].copy()
                seed[0] = state
                opts["initial_guess"] = seed, us[i].copy()
            result = solve(ref, torque, **opts)
            np.testing.assert_allclose(
                result.diagnostics["max_dynamics_gap"], prev[i]["gap"], atol=1e-10
            )
            if history == "oracle":
                np.testing.assert_allclose(
                    result.mpc.xs[0].numpy(), xs[i], atol=1e-9, rtol=0
                )
                np.testing.assert_allclose(
                    result.mpc.us[0].numpy(), us[i], atol=1e-9, rtol=0
                )
            return result

        pl.solve = hook
        return w

    with driver.loaded.payload(c["kg"], (0.0, c["dy"] / 1000, 0)):
        robot = p.load_go2_arm()
        task = driver.loaded.reach(robot, c["d"] / 1000)
        if (
            p.model_identity(robot) != c["expected"]["model"]
            or p.digest(task.nominal_states.tobytes()) != c["expected"]["prior"]
        ):
            raise ValueError("prior")
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(p, "ScheduledWWorker", factory),
        ):
            try:
                driver.episode(
                    robot,
                    task,
                    "BC",
                    x,
                    "shift",
                    cap,
                    Path(tmp),
                    lateral_mm=y,
                    height_mm=h,
                    pitch_deg=pitch,
                    roll_deg=roll,
                    record_events=True,
                )
            except Captured:
                pass
    if frozen["time"] != 3.5 or not all(np.isfinite(v).all() for v in frozen.values()):
        raise ValueError("snapshot")
    np.savez_compressed(output, **frozen)
    print(name, history, np.max(abs(frozen["state"] - xs[7, 0])), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    root.mkdir(exist_ok=True, parents=True)
    cfg = plan()
    protocol = p.verify(p.load_go2_arm())
    for k in ("settings", "versions", "manifest", "model", "baseline"):
        if json.loads(json.dumps(protocol[k])) != cfg["protocol"][k]:
            raise ValueError(k)
    for f, h in cfg["scripts"].items():
        if sha(HERE / f) != h:
            raise ValueError(f)
    for history in ("oracle", "teacher"):
        for c in cfg["jobs"]:
            file = root / (history + "_" + c["name"] + ".npz")
            if not file.exists():
                capture(c, history, file)
        cfg[history] = {f.name: sha(f) for f in root.glob(history + "_*.npz")}
        cfg["capture"] = sha(Path(__file__))
        cfg["bank"] = sha(B / "lock.json")
        (root / "lock.json").write_text(json.dumps(cfg, indent=2))
