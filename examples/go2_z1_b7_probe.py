"""Post-hoc simulation only. Test wider action bounds on every joint failure."""

import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import go2_z1_b7 as b7
import torch
from go2_z1_boundary import read


def probe(job):
    root, src, c = job
    dst = root / c["name"]
    dst.mkdir()
    offset = (c["dx"] / 1000, c["dy"] / 1000, 0)
    with b7.driver.loaded.payload(c["kg"], offset):
        robot = b7.p.load_go2_arm()
        task = b7.driver.loaded.reach(robot, c["d"] / 1000)
        old = read(src / c["name"] / "model.json")
        if old["model"] != b7.p.model_identity(robot) or old["prior"] != b7.p.digest(
            task.nominal_states.tobytes()
        ):
            raise ValueError("model or common prior changed")
        for bias in (-105, -120):
            b7.driver.episode(robot, task, "BC", bias, "shift", 5, dst)


if __name__ == "__main__":
    src, root = map(Path, sys.argv[1:])
    torch.set_num_threads(1)
    selected = []
    for c in read(src / "config.json")["jobs"]:
        completed = [
            read(src / c["name"] / policy / f"BC_{bias}_shift_5.json")["complete"]
            for policy, bias in (("fixed", -90), ("rule", c["rule"]))
        ]
        if not any(completed):
            selected.append(c)
    root.mkdir(parents=True)
    (root / "config.json").write_text(
        json.dumps(dict(post_hoc=True, jobs=selected, biases=[-105, -120], cap=5), indent=2)
    )
    with ProcessPoolExecutor(8, mp_context=multiprocessing.get_context("fork")) as pool:
        list(pool.map(probe, [(root, src, c) for c in selected]))
