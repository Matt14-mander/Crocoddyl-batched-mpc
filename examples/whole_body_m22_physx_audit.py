"""Recompute physical drift independently of the controller's acceptance flag."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from go2_z1_hive import NativeController
from whole_body_m22 import cases


def audit(folder, out):
    model = NativeController(cases()[0])
    saved = torch.load(folder / "pilot.pt", map_location="cpu", weights_only=True)
    history = json.loads((folder / "physx.json").read_text())
    data = saved["replay"]["data"]
    assert all(torch.isfinite(t).all() for t in saved["agent"]["model"].values())
    ids = [tuple(row) for row in data["identity"].tolist()]
    assert len(set(ids)) == len(ids) == len(history) * 4
    rows = []
    for k, h in enumerate(history):
        inputs = np.load(folder / f"x{k}.npy")
        replies = np.load(folder / f"y{k}.npy")
        post = np.load(folder / f"post{k}.npy")
        for i, (r, y) in enumerate(zip(inputs, replies, strict=True)):
            j = ids.index((i, int(r[0]), int(r[1])))
            np.testing.assert_array_equal(y[:2], r[:2])
            assert bool(data["terminated"][j]) == h["failed"][i]
            assert bool(data["next_obs"][j, -6]) == bool(y[2]) == h["valid"][i]
            np.testing.assert_allclose(
                data["next_obs"][j, 13:62].numpy(), post[i, 6:55], atol=1e-6, rtol=1e-6
            )
            x = r[5:54]
            fk = model.robot.evaluate(x[:25], x[25:])
            drift = 1000 * (fk.foot_positions - model.planner.anchors)
            rows.append(
                dict(
                    step=k,
                    i=i,
                    epoch=int(r[0]),
                    seq=int(r[1]),
                    accepted=int(y[2]),
                    terminal=int(h["failed"][i]),
                    peak_tcp_plan_mm=y[5],
                    foot_max_mm=np.linalg.norm(drift, axis=1).max(),
                    foot_dx_mm=drift[0, 0],
                    foot_dz_mm=drift[0, 2],
                    wrist_rad_s=x[-1],
                    reward=float(data["reward"][j]),
                )
            )
    out.mkdir(parents=True, exist_ok=True)
    with (out / "physx.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (out / "physx_train.json").write_bytes((folder / "train.json").read_bytes())
    print(len(rows), saved["agent"]["updates"], sum(r["accepted"] for r in rows))


if __name__ == "__main__":
    audit(Path(sys.argv[1]), Path(sys.argv[2]))
