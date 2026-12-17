"""Allow exactly one retry from the original shifted trajectory on invalid tail plans."""

import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import go2_z1_loaded_loop as study
import torch

p = study.p


def run(job):
    out, d, mass = job
    folder = out / f"d{d}_m{mass}"
    folder.mkdir()
    with study.loaded.payload(mass):
        r = p.load_go2_arm()
        common = study.loaded.reach(r, 0.001 * d)
        for mode, cap in (("shift", 6), ("consistent", 100)):
            study.episode(r, common, "BC", -60, mode, cap, folder)
        events = []

        class Guard(p.ScheduledWWorker):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                original = self.engine.planner.solve

                def evaluate(ref, *a, **opts):
                    t = perf_counter()
                    plan = original(ref, *a, **opts)
                    if self.seed is not None and not plan.diagnostics.get(
                        "accepted_for_task", False
                    ):
                        opts["initial_guess"] = self.seed
                        backup = original(ref, *a, **opts)
                        events.append(
                            dict(
                                seq=self.req.sequence,
                                first_iterations=int(plan.mpc.iterations[0]),
                                first_ms=plan.solve_time_s * 1000,
                                failures=plan.diagnostics["failures"],
                                retry_valid=bool(
                                    backup.diagnostics.get("accepted_for_task", False)
                                ),
                                elapsed_ms=1000 * (perf_counter() - t),
                            )
                        )
                        return backup
                    return plan

                self.engine.planner.solve = evaluate
                worker = self.engine.solve

                def remember(req):
                    self.req = req
                    self.seed = None
                    return worker(req)

                self.engine.solve = remember
                registry.append(self)

        registry = []
        fill = study.consistent

        def save_seed(pl, ref, seed, cut):
            registry[-1].seed = seed
            return fill(pl, ref, seed, cut)

        with (
            patch.object(p, "ScheduledWWorker", Guard),
            patch.object(study, "consistent", save_seed),
        ):
            study.episode(r, common, "BC", -60, "consistent", 3, folder)
        (folder / "retry.json").write_text(json.dumps(events, indent=2))


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    cfg = p.verify(p.load_go2_arm())
    cfg.update(script=p.digest(Path(__file__).read_bytes()), first_cap=3, backup_cap=3)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context("fork")) as pool:
        list(pool.map(run, [(out, 300, 1.0), (out, 200, 3.0)]))
