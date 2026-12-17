"""Experimental tail-only warm-start replacement, scoped to the scheduled test worker."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import crocoddyl
import go2_z1_body_loop as loop
import numpy as np
import torch

pilot = loop.pilot


def fill(planner, ref, initial, cut):
    if not 0 < cut < len(initial[1]):
        raise ValueError("shift outside horizon")
    x, u = (a.copy() for a in initial)
    x[cut + 1 :] = ref.nominal_states[cut + 1 :]
    diff = planner._differential(crocoddyl.CostModelSum(planner.physical_state, 18))
    data = diff.createData()
    for k in range(cut, len(u)):
        native = planner._native_state(ref.nominal_states[k])
        native[25:] = 0
        u[k] = planner._canonical_control(np.asarray(diff.quasiStatic(data, native)))
    return x, u


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    robot = pilot.load_go2_arm()
    meta = pilot.verify(robot)
    meta.update(
        script=pilot.digest(Path(__file__).read_bytes()),
        loop=pilot.digest(Path(loop.__file__).read_bytes()),
    )
    (out / "config.json").write_text(json.dumps(meta, indent=2))
    events = []

    class TailWorker(pilot.ScheduledWWorker):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            engine = self.engine
            original = engine.solve
            solve = engine.planner.solve

            def intercept(ref, *args, **opts):
                req = self.current
                if engine.cached is not None:
                    ps = engine.planner.settings
                    shift = (req.snapshot.time - engine.cached[1]) / ps.dt
                    if 0 < shift < ps.nodes and abs(shift - round(shift)) < 1e-7:
                        cut = ps.nodes - round(shift)
                        begin = perf_counter()
                        opts["initial_guess"] = fill(
                            engine.planner, ref, opts["initial_guess"], cut
                        )
                        events.append(
                            dict(seq=req.sequence, ms=1000 * (perf_counter() - begin), cut=cut)
                        )
                return solve(ref, *args, **opts)

            def remember(req):
                self.current = req
                return original(req)

            engine.planner.solve = intercept
            engine.solve = remember

    with patch.object(pilot, "ScheduledWWorker", TailWorker):
        for index in (0, 1):
            folder = out / f"high_low-{index}"
            folder.mkdir()
            common = pilot.task(robot, "high_low", index)
            for m, ch in (("none", "zero"), ("BC", "both"), ("SC", "both")):
                events.clear()
                loop.episode(robot, common, index, 100, 3, m, ch, folder)
                (folder / f"fill_{m}.json").write_text(json.dumps(events))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)
