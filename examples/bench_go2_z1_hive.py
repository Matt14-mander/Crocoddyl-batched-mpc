"""Replay actual 200 ms closed-loop inputs through native and IPC controllers."""

import csv
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from go2_z1_hive import NOUT, NativeController, cluster
from whole_body_m21 import design


def replay(root, sizes):
    cases = [task[0] for task in design(root) if task[1:4] == (200, 5, 1)]
    xs = []
    gold = []
    times = []
    for case in cases:
        path = root / case["name"]
        ref = json.loads(next(path.glob("BC*.json")).read_text())
        x = np.load(path / "inputs.npy")
        assert x.shape == (40, 73) and ref["accepted"] == 40
        kernel = NativeController(case)
        answers = []
        for j, row in enumerate(x):
            req = np.r_[1, j + 1, j, 1, row]
            t = perf_counter()
            y = kernel.step(req, j == 0)
            times.append((0, case["name"], j, (perf_counter() - t) * 1000))
            plan = ref["plans"][j]
            assert y.shape == (NOUT,) and np.isfinite(y).all()
            np.testing.assert_allclose(y[2:4], [plan["valid"], plan["iters"]], rtol=0, atol=0)
            np.testing.assert_allclose(
                y[5], 1000 * plan["plan_tcp_m"], atol=1e-8, rtol=0, err_msg=str(j)
            )
            answers.append(y)
        xs.append(x)
        gold.append(answers)
        print(case["name"], "serial ok", flush=True)
    for n in sizes:
        with cluster([cases[i % 3] for i in range(n)]) as server:
            for epoch in range(1, 4):
                idx = np.arange(n) % 3
                for j in range(40):
                    rows = np.column_stack(
                        (np.tile([epoch, j + 1, j, 1], (n, 1)), np.asarray(xs)[idx, j])
                    )
                    expected = np.asarray(gold)[idx, j]
                    expected[:, 0] = epoch
                    t = perf_counter()
                    y = server.batch(rows, j == 0)
                    ms = (perf_counter() - t) * 1000
                    np.testing.assert_array_equal(y, expected)
                    times.append((n, epoch, j, ms))
                print(n, epoch, "exact", flush=True)
        print(
            n,
            "ms",
            np.percentile([ms for k, _, j, ms in times if k == n and j], [50, 95]),
            flush=True,
        )
        with (root / "ipc.csv").open("w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["workers", "run", "step", "ms"])
            w.writerows(times)


if __name__ == "__main__":
    torch.set_num_threads(1)
    replay(Path(sys.argv[1]), list(map(int, sys.argv[2:])) or [1, 2, 4, 8])
