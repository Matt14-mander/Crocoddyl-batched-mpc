"""Identify shifted-tail contributions with independent one, three and full solves."""

import argparse
import json
from pathlib import Path

import go2_z1_reference_matched as prev
import numpy as np
import torch

pilot = prev.pilot


def defects(planner, ref, snap, x, u):
    problem = planner.build_problem(ref, snap.previous_torque, initial_state=snap.state)
    controls = [planner._native_control(v) for v in u]
    states = [
        np.r_[planner._native_state(q), problem.x0[49:] if not k else controls[k - 1]]
        for k, q in enumerate(x)
    ]
    cost = problem.calc(states, controls)
    gaps = np.array(
        [
            planner.state.diff(node.xnext, states[k + 1])
            for k, node in enumerate(problem.runningDatas)
        ]
    )
    return dict(
        initial_cost=float(cost),
        gap_position=np.max(abs(gaps[:, :24]), axis=1).tolist(),
        gap_velocity=np.max(abs(gaps[:, 24:48]), axis=1).tolist(),
    )


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    robot = pilot.load_go2_arm()
    meta = pilot.verify(robot)
    old = json.loads((prev.SOURCE / "b0.json").read_text())
    if meta["manifest"] != old["manifest"]:
        raise ValueError("baseline mismatch")
    meta["script"] = pilot.digest(Path(__file__).read_bytes())
    (out / "config.json").write_text(json.dumps(meta, indent=2))
    with (out / "probe.jsonl").open("x") as f:
        for key, engines, w, req, warm, sha, points, cold in prev.entries(robot, old):
            with np.load(prev.SOURCE / (key + ".npz")) as z:
                shift = (z["time"] - z["prev_time"]) / pilot.PS.dt
                if abs(shift - round(shift)) > 1e-7:
                    raise ValueError(shift)
                cut = pilot.PS.nodes - round(shift)
            for name in ("warm", "cold", "tail", "prefix"):
                x, u = (a.copy() for a in warm)
                if name == "cold":
                    x, u = cold
                if name == "tail":
                    x[cut + 1 :] = cold[0][cut + 1 :]
                    u[cut:] = cold[1][cut:]
                if name == "prefix":
                    x[: cut + 1] = cold[0][: cut + 1]
                    u[:cut] = cold[1][:cut]
                ref = w.for_whole_body()
                diag = defects(engines[100].planner, ref, req.snapshot, x, u)
                for cap in (1, 3, 100):
                    entry = (key, engines[cap], w, req, (x, u), sha)
                    row, _, _ = pilot.replay(entry, np.zeros((25, 6)), np.zeros((6, 2)))
                    row.update(init=name, cap=cap, cut=cut, **diag)
                    print(json.dumps(row, allow_nan=False), file=f, flush=True)
            print(key, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)
