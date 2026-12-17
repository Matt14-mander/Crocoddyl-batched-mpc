"""Run complete paired blocks. Prespecify actions before starting any simulation."""

import json, multiprocessing, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
import go2_z1_b7 as b7
import phase_b81 as experiment
from go2_z1_boundary import read

p = b7.p
driver = b7.driver
prior = (
    Path(__file__).resolve().parents[1] / "docs/benchmarks/go2_z1_adaptive_2026-12-17"
)


def block(job):
    root, c = job
    folder = root / c["name"]
    folder.mkdir()
    empty = p.load_go2_arm()
    offset = (c["dx"] / 1000, c["dy"] / 1000, 0)
    with driver.loaded.payload(c["kg"], offset):
        robot = p.load_go2_arm()
        task = driver.loaded.reach(robot, c["d"] / 1000)
        for state in task.nominal_states[::20]:
            driver.loaded.check(empty, robot, c["kg"], state[:25], offset)
        target = task.guidance.samples[80].tcp_pose
        np.testing.assert_allclose(target[:3, :3], np.eye(3), atol=1e-8)
        np.testing.assert_allclose(
            target[0, 3], 0.3794413575010478 + c["d"] / 1000, atol=1e-8
        )
        info = dict(
            model=p.model_identity(robot),
            target=target.tolist(),
            prior=p.digest(task.nominal_states.tobytes()),
            mass=robot.total_mass,
        )
        if c["panel"] == "B7" and info != read(prior / c["name"] / "model.json"):
            raise ValueError("B7 model or prior mismatch")
        (folder / "model.json").write_text(json.dumps(info))
        for arm in c["order"]:
            dest = folder / arm
            dest.mkdir()
            driver.episode(robot, task, "BC", c["actions"][arm], "shift", 5, dest)
    return c["name"]


if __name__ == "__main__":
    root = Path(sys.argv[1])
    torch.set_num_threads(1)
    fit = experiment.rule.fit()
    jobs = list(experiment.design(fit))
    cfg = p.verify(p.load_go2_arm())
    old = read(prior / "config.json")
    for key in ("baseline", "manifest", "settings", "versions", "model", "rule"):
        if json.loads(json.dumps(fit if key == "rule" else cfg[key])) != old[key]:
            raise ValueError(key)
    cfg.update(
        rule=fit,
        jobs=jobs,
        cap=5,
        method="BC",
        init="shift",
        latency_s=0.25,
        scripts={
            Path(f).name: p.digest(Path(f).read_bytes())
            for f in (
                __file__,
                experiment.__file__,
                experiment.rule.__file__,
                driver.__file__,
                driver.loaded.__file__,
            )
        },
    )
    root.mkdir(parents=True)
    (root / "config.json").write_text(json.dumps(cfg, indent=2))
    with ProcessPoolExecutor(8, mp_context=multiprocessing.get_context("fork")) as pool:
        for i, name in enumerate(pool.map(block, [(root, c) for c in jobs])):
            print(i + 1, name, flush=True)
