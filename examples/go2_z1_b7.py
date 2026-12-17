"""Paired held-out reaches. Write every action before running any episode."""

import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import go2_z1_loaded_loop as driver
import numpy as np
import phase_b_rule as rule
import torch

p = driver.p


def pair(job):
    root, c = job
    folder = root / c["name"]
    folder.mkdir()
    empty = p.load_go2_arm()
    offset = (c["dx"] / 1000, c["dy"] / 1000, 0)
    with driver.loaded.payload(c["kg"], offset):
        robot = p.load_go2_arm()
        common = driver.loaded.reach(robot, c["d"] / 1000)
        for state in common.nominal_states[::20]:
            driver.loaded.check(empty, robot, c["kg"], state[:25], offset)
        target = common.guidance.samples[80].tcp_pose
        np.testing.assert_allclose(target[:3, :3], np.eye(3), atol=1e-8)
        np.testing.assert_allclose(target[0, 3], 0.3794413575010478 + c["d"] / 1000, atol=1e-8)
        info = dict(
            model=p.model_identity(robot),
            target=target.tolist(),
            prior=p.digest(common.nominal_states.tobytes()),
            mass=robot.total_mass,
        )
        (folder / "model.json").write_text(json.dumps(info))
        for policy in c["order"]:
            dest = folder / policy
            dest.mkdir()
            driver.episode(
                robot, common, "BC", c["rule"] if policy == "rule" else -90, "shift", 5, dest
            )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    root.mkdir(parents=True)
    torch.set_num_threads(1)
    model = rule.fit()
    jobs = list(rule.design(model))
    config = p.verify(p.load_go2_arm())
    config.update(
        rule=model,
        jobs=jobs,
        cap=5,
        method="BC",
        init="shift",
        scripts={
            Path(f).name: p.digest(Path(f).read_bytes())
            for f in (__file__, rule.__file__, driver.__file__, driver.loaded.__file__)
        },
    )
    (root / "config.json").write_text(json.dumps(config, indent=2))
    with ProcessPoolExecutor(8, mp_context=multiprocessing.get_context("fork")) as pool:
        list(pool.map(pair, [(root, c) for c in jobs]))
