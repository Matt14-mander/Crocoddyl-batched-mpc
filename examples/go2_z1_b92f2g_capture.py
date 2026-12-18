"""Replay F4 through the last accepted packet and freeze the first failed input."""

from pathlib import Path
from dataclasses import fields
from unittest.mock import patch
import sys, tempfile
import numpy as np
from go2_z1_b92f2e_capture import (
    OLD,
    HERE,
    p,
    sha,
    read,
    workers,
    Stop,
    setup,
    lock,
    play,
)
from go2_z1_b92f2f import decide

HIST = {"F4": (OLD.with_name("go2_z1_b92f2f_2026-12-18"), "F4")}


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
            res, _ = decide(pl, solve, "F4", plan["cut"], ref, prev, **opts)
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
        if not read(source(c, h, k))["complete"]
    ]


if __name__ == "__main__":
    root = Path(sys.argv[1])
    root.mkdir(exist_ok=True, parents=True)
    batch = jobs(root, setup())
    assert len(batch) == 9
    lock(
        root / "source.json",
        dict(
            config=sha(OLD / "config.json"),
            scripts={
                f: sha(HERE / f)
                for f in [
                    "go2_z1_b92f2c.py",
                    "go2_z1_b92f2d.py",
                    "go2_z1_b92f2e.py",
                    "go2_z1_b92f2e_capture.py",
                    "go2_z1_b92f2f.py",
                    Path(__file__).name,
                ]
            },
            inputs={path.name: sha(source(c, h, k)) for c, h, k, path in batch},
        ),
    )
    workers([t for t in batch if not t[-1].exists()], capture)
    lock(root / "snapshots.json", {path.name: sha(path) for c, h, k, path in batch})
