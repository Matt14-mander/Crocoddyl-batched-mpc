"""M1 constant residual targets. Isolated fork workers, one native solver per process."""

import csv
import json
import multiprocessing as mp
import sys
import traceback
from pathlib import Path
from unittest.mock import patch

import numpy as np
import whole_body_env as env

ROOT = Path(__file__).resolve().parents[1] / "docs/benchmarks"
AXES = ("x", "y", "z", "pitch", "roll")


def cases():
    with (ROOT / "go2_z1_m0_2026-12-20/replay.csv").open() as f:
        names = [r["name"] for r in csv.DictReader(f) if r["strict"] == "0"]
    if len(names) != 15:
        raise ValueError("grid")
    return names


def grid():
    for a in [np.zeros(5)] + [e * s for e in np.eye(5) for s in (-1, 1, -2, 2)]:
        for name in cases():
            yield name, a.tolist()


def project(action, previous):
    # Diagnostics allow twice the target range while retaining the M0 slew rate.
    if np.shape(action) != (5,) or not np.all(np.abs(action) <= 2):
        raise ValueError("target")
    return previous + np.clip(action * env.SCALE - previous, -env.SCALE / 2, env.SCALE / 2)


def run(task):
    from go2_z1_b81_analysis import force_metrics

    c, a, out = task
    dest = out / "metrics.json"
    try:
        if dest.exists():
            r = json.loads(dest.read_text())
            if r["name"] != c["name"] or r["action"] != a:
                raise ValueError("different run")
            return True
        with patch.object(env, "project", project):
            rows, m = env.rollout(c, lambda _: a, out)
        stem = f"BC_{c['actions']['scaled'][0]}_shift_5"
        log = json.loads((out / (stem + ".json")).read_text())
        with np.load(out / (stem + ".npz")) as z:
            m.update(force_metrics(z["forces"], z["t"]))
            if not any(a):
                with np.load(
                    ROOT / "go2_z1_b92f2h1_2026-12-18" / c["name"] / "G4" / (stem + ".npz")
                ) as old:
                    for k in ("q", "tau", "forces", "guidance"):
                        np.testing.assert_array_equal(z[k], old[k])
        np.testing.assert_allclose(rows[3]["delta"], env.SCALE * a)
        m.update(
            action=a,
            rmse=log["original_task_tcp_rmse_m"] * 1000,
            iters=sum(r["iters"] for r in rows),
            cap=sum(r["iters"] == 5 for r in rows),
            converged=sum(r["converged"] for r in rows),
            repair=sum(r["repair"] for r in rows),
            retained=sum(r["retained"] for r in rows),
            solver_ms=float(np.median([r["solver_ms"] for r in rows])),
            failures=log["failures"],
        )
        tmp = out / "metrics.tmp"
        tmp.write_text(json.dumps(m, allow_nan=False))
        tmp.replace(dest)
        return True
    except Exception:
        print(out, traceback.format_exc(), flush=True)
        return False


def main(out, workers, plan):
    from go2_z1_b92f2h1 import configuration

    jobs = {c["name"]: c for c in configuration()["jobs"]}
    pairs = list(grid()) if not plan else json.loads(Path(plan).read_text())
    tasks = [(jobs[n], a, out / f"{i:04d}") for i, (n, a) in enumerate(pairs)]
    print("start", len(tasks), flush=True)
    with mp.get_context("fork").Pool(workers) as pool:
        failed = 0
        for i, ok in enumerate(pool.imap_unordered(run, tasks), 1):
            failed += not ok
            if i % 15 == 0 or i == len(tasks):
                print(i, failed, flush=True)
    if failed:
        raise RuntimeError(f"{failed} failed")


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else None)
