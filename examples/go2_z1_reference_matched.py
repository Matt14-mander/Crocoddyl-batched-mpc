"""Frozen W replay on the 18 archived states, independent solves per cap."""

import argparse
import json
from dataclasses import replace
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import go2_z1_reference_compare as pilot
import numpy as np
import phase_b_matched as matched
import pinocchio as pin
import torch

from crocoddyl_batched_mpc.controllers.async_whole_body import WWorkerEngine
from crocoddyl_batched_mpc.controllers.rolling_whole_body_cpu import common_seed

SOURCE = Path(__file__).resolve().parents[1] / "docs/benchmarks/go2_z1_phase_b_2026-12-16"
CAPS = (1, 3, 5, 100)
MODES = ("raw", "rms", "peak")
SEED = 20261217


def entries(robot, meta):
    checks = {
        r["snapshot"]: r
        for r in map(json.loads, (SOURCE / "script.jsonl").read_text().splitlines())
    }
    for name, index in product(("hold", "reach", "high_low"), (0, 1)):
        common = pilot.task(robot, name, index)
        engines = {
            cap: WWorkerEngine(
                robot.config, common, replace(pilot.PS, max_iterations=cap), pilot.AsyncSettings()
            )
            for cap in CAPS
        }
        for frac in (20, 50, 80):
            key = f"{name}-{index}-{frac}"
            path = SOURCE / (key + ".npz")
            sha = pilot.digest(path.read_bytes())
            base = checks[key]
            if sha != base["input_sha"]:
                raise ValueError(key)
            with np.load(path) as z:
                snap = SimpleNamespace(
                    time=float(z["time"]), state=z["state"], previous_torque=z["torque"]
                )
                req = SimpleNamespace(snapshot=snap, sequence=int(z["sequence"]))
                seed = (z["seed_x"], z["seed_u"])
                w = pilot.preview_window(robot, common, snap.time, pilot.PS)
                for field, value in vars(w.for_whole_body()).items():
                    np.testing.assert_allclose(
                        value, z[field], rtol=0, atol=1e-12, err_msg=key + field
                    )
                for e in engines.values():
                    np.testing.assert_array_equal(e.planner.anchors, z["anchors"])
                np.testing.assert_array_equal(seed[0][0], snap.state)
            sample = (key, engines[100], w, req, seed, sha)
            row, _, _ = pilot.replay(sample, np.zeros((25, 6)), np.zeros((6, 2)))
            if (
                row["ref_sha"] != base["ref_sha"]
                or row["iters"] != base["iters"]
                or not row["valid"]
            ):
                raise ValueError((key, row, base))
            np.testing.assert_allclose(row["cost"], base["cost"], rtol=0, atol=1e-10)
            cold = common_seed(engines[100].planner, w, snap.state)
            yield key, engines, w, req, seed, sha, np.array(meta["points"][key]), cold


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    robot = pilot.load_go2_arm()
    old = json.loads((SOURCE / "b0.json").read_text())
    info = pilot.verify(robot)
    for key in ("model", "manifest", "scripts", "versions"):
        if info[key] != old[key]:
            raise ValueError((key, info[key], old[key]))
    info["scripts"].update(
        {p.name: pilot.digest(p.read_bytes()) for p in [Path(__file__), Path(matched.__file__)]}
    )
    info.update(seed=SEED, caps=CAPS, modes=MODES)
    (out / "config.json").write_text(json.dumps(info, indent=2))
    ops = matched.matrices()
    data = list(entries(robot, old))
    print("script replay verified", len(data), flush=True)
    rng = np.random.default_rng(SEED)
    fk = robot.model.createData()

    def solve(entry, mode, m, cap, start):
        key, engines, w, req, seed, sha, points, cold = entry
        engine = engines[cap]
        p = matched.scaled(ops[m], points, mode)
        args = (key, engine, w, req, seed if start == "warm" else cold, sha)
        row, x, _ = pilot.replay(args, ops[m], p)
        row.update(
            mode=mode,
            method=m,
            cap=cap,
            start=start,
            input_mm=float(1000 * np.linalg.norm(p, axis=1).max()),
        )
        target = w.for_whole_body().com_positions.copy()
        target[:, :2] += ops[m] @ p
        if np.isfinite(x).all():
            actual = np.stack([pin.centerOfMass(robot.model, fk, state[:25]).copy() for state in x])
            row["com_xy_rmse_mm"] = float(
                1000 * np.sqrt(np.mean(np.sum((actual[:, :2] - target[:, :2]) ** 2, axis=1)))
            )
        return row

    with (out / "static.jsonl").open("x") as log:
        for key, engines, w, req, _, sha, points, _cold in data:
            ref = w.for_whole_body()
            com = ref.com_positions.copy()
            com[:, :2] += ops["J"] @ matched.scaled(ops["J"], points, "raw")
            plan = engines[100].planner.solve(
                replace(ref, com_positions=com),
                req.snapshot.previous_torque,
                initial_state=req.snapshot.state,
            )
            d = plan.diagnostics
            print(
                json.dumps(
                    dict(
                        snapshot=key,
                        sha=sha,
                        accepted=bool(d.get("accepted_for_task", False)),
                        failures=d["failures"],
                        error=d["solver_error"],
                        converged=bool(plan.converged),
                    )
                ),
                file=log,
                flush=True,
            )
    with (out / "runs.jsonl").open("x") as f:
        order = 0
        warmed = set()
        for i in rng.permutation(len(data)):
            entry = data[i]
            if id(entry[1]) not in warmed:
                for cap in CAPS:
                    solve(entry, "raw", "J", cap, "warm")
                warmed.add(id(entry[1]))
            cells = list(product(MODES, ops, CAPS, ("warm", "cold")))
            rng.shuffle(cells)
            for args in cells:
                row = solve(entry, *args)
                row["order"] = order
                order += 1
                print(json.dumps(row, allow_nan=False), file=f, flush=True)
            print(order, entry[0], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)
