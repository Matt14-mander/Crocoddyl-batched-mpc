"""Re-evaluate recorded controller requests without a second physics simulation."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from go2_z1_hive import NativeController
from whole_body_m22 import cases
from whole_body_m23_analysis import write


def replay(root, out):
    torch.set_num_threads(1)
    rows = []
    for group, i in [("mix", 3), ("soft", 1), ("sac", 0), ("sac_soft", 0)]:
        path = root / group
        cfg = json.loads((path / "design.json").read_text())[i]
        ctrl = NativeController(dict(cases()[0], m23="rolling", **cfg))
        errors = []
        for k in range(53):
            actual = ctrl.step(np.load(path / f"input{k}.npy")[i], k == 0)
            expected = np.load(path / f"y{k}.npy")[i]
            np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=1e-9)
            errors.append(abs(actual - expected).max())
        rows.append(dict(run=f"{group}_{i}", steps=len(errors), max_abs=max(errors)))
        print(rows[-1], flush=True)
    write(out / "replay.csv", rows)


if __name__ == "__main__":
    replay(*map(Path, sys.argv[1:]))
