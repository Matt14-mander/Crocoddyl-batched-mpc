"""Replay the exact oracle snapshot at 3.5 s without feeding probes to the plant."""

from dataclasses import replace
from pathlib import Path
import sys
import subprocess
import csv
from unittest.mock import patch
import numpy as np
from go2_z1_b92f2b import p, driver, torch, plan, sha, read
from phase_b92e import write


def probe(c, root, rows):
    folder = root / c["name"]
    with np.load(folder / "teacher.npz") as data:
        xs, us = data["xs"], data["us"]
    worker = p.ScheduledWWorker

    def factory(*args, **kw):
        w = worker(*args, **kw)
        planner = w.engine.planner
        solve = planner.solve
        count = 0

        def hook(ref, *a, **opts):
            nonlocal count
            i = count
            count += 1
            result = solve(ref, *a, **opts)
            np.testing.assert_allclose(
                result.mpc.xs[0].numpy(), xs[i], rtol=0, atol=1e-9
            )
            np.testing.assert_allclose(
                result.mpc.us[0].numpy(), us[i], rtol=0, atol=1e-9
            )
            if i == 7:
                np.testing.assert_allclose(
                    opts["initial_state"], xs[i, 0], atol=1e-9, rtol=0
                )
                settings = planner.settings
                for cap in (5, 10):
                    planner.settings = replace(settings, max_iterations=cap)
                    for mode in ("shift", "teacher"):
                        seed = (
                            opts["initial_guess"]
                            if mode == "shift"
                            else (xs[i].copy(), us[i].copy())
                        )
                        v = solve(
                            ref,
                            *a,
                            initial_guess=seed,
                            initial_state=opts["initial_state"],
                        )
                        d = v.diagnostics
                        rows.append(
                            dict(
                                name=c["name"],
                                dy=c["dy"],
                                seq=8,
                                mode=mode,
                                cap=cap,
                                oracle_gap=result.diagnostics["max_dynamics_gap"],
                                gap=d["max_dynamics_gap"],
                                valid=int(d["accepted_for_task"]),
                                failures="|".join(d["failures"]),
                            )
                        )
                planner.settings = settings
            return result

        w.engine.planner.solve = hook
        return w

    x, y, h, pitch, roll = c["actions"]["scaled"]
    with driver.loaded.payload(c["kg"], (0.0, c["dy"] / 1000, 0)):
        robot = p.load_go2_arm()
        task = driver.loaded.reach(robot, c["d"] / 1000)
        if p.digest(task.nominal_states.tobytes()) != c["expected"]["prior"]:
            raise ValueError("trajectory")
        import tempfile

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(p, "ScheduledWWorker", factory),
        ):
            driver.episode(
                robot,
                task,
                "BC",
                x,
                "shift",
                50,
                Path(tmp),
                lateral_mm=y,
                height_mm=h,
                pitch_deg=pitch,
                roll_deg=roll,
                record_events=True,
            )


if __name__ == "__main__":
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    rows = []
    for c in plan()["jobs"]:
        if (
            sha(root / c["name"] / "teacher.npz")
            != read(root / "lock.json")["teachers"][c["name"]]
        ):
            raise ValueError("digest")
        if len(sys.argv)==3:
            if c["name"]==sys.argv[2]:
                probe(c,root,rows)
                write(root/c["name"]/"probe.csv",rows)
                sys.exit(0)
            continue
        path=root/c["name"]/"probe.csv"
        if not path.exists():
            subprocess.run([sys.executable,"-u",__file__,str(root),c["name"]],check=True)
        with path.open() as f:
            rows.extend(csv.DictReader(f))
    if len(rows) != 20:
        raise ValueError("incomplete")
    write(root / "snapshot.csv", rows)
