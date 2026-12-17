"""Paired initialization study with identical initial state and target for each solve."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from go2_z1_loaded_loop import consistent, fill, loop, p, perturb
from go2_z1_tail_probe import defects, prev


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    robot = p.load_go2_arm()
    torch.set_num_threads(1)
    meta = p.verify(robot)
    meta.update(script=p.digest(Path(__file__).read_bytes()))
    (out / "config.json").write_text(json.dumps(meta, indent=2))
    old = json.loads((prev.SOURCE / "b0.json").read_text())
    methods = {"shift": None, "nominal": fill, "consistent": consistent}
    rng = np.random.default_rng(20261217)
    with (out / "probe.jsonl").open("x") as f:
        for key, engines, w, req, warm, sha, _, cold in prev.entries(robot, old):
            with np.load(prev.SOURCE / (key + ".npz")) as data:
                np.testing.assert_allclose(data["time"] - data["prev_time"], 0.5)
            name, index, _ = key.split("-")
            for m in ("BC", "SC"):
                d = loop.curve({"hold": 4, "reach": 6, "high_low": 12}[name], m, int(index))(
                    w.guidance.times
                )
                ref = perturb(w.for_whole_body(), d, "both")
                for mode in rng.permutation(list(methods)):
                    planner = engines[100].planner
                    fn = methods[mode]
                    t = perf_counter()
                    seed = warm if fn is None else fn(planner, ref, warm, 14)
                    fill_ms = (perf_counter() - t) * 1000
                    np.testing.assert_array_equal(seed[0][:15], warm[0][:15])
                    np.testing.assert_array_equal(seed[1][:14], warm[1][:14])
                    diag = defects(planner, ref, req.snapshot, *seed)
                    for cap in (1, 3, 100):
                        args = (key, engines[cap], w, req, seed, sha)
                        row, _, _ = p.replay(args, np.eye(25), d)
                        row.update(mode=mode, method=m, cap=cap, fill_ms=fill_ms, **diag)
                        print(json.dumps(row, allow_nan=False), file=f, flush=True)
            print(key, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
