"""Run B8.2 under the frozen B8.1 controller."""
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import torch
import go2_z1_b81 as run
import phase_b82 as exp
from go2_z1_boundary import read


if __name__ == "__main__":
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    cfg = run.p.verify(run.p.load_go2_arm())
    prior = read(exp.TRAIN.with_name("config.json"))
    cfg["rule"] = exp.old.rule.fit()
    for key in ("baseline", "manifest", "settings", "versions", "model", "rule"):
        if json.loads(json.dumps(cfg[key])) != prior[key]:
            raise ValueError(key)
    model = exp.fit()
    jobs = list(exp.design(model, cfg["rule"]))
    cfg.update(rear=model, jobs=jobs, cap=5, method="BC", init="shift", latency_s=0.25,
               scripts={Path(f).name: run.p.digest(Path(f).read_bytes()) for f in
                        (__file__, exp.__file__, run.__file__, exp.old.__file__, run.driver.__file__,
                         run.driver.loaded.__file__)})
    root.mkdir(parents=True)
    (root / "config.json").write_text(json.dumps(cfg, indent=2))
    with ProcessPoolExecutor(8, mp_context=multiprocessing.get_context("fork")) as pool:
        for i, name in enumerate(pool.map(run.block, [(root, c) for c in jobs])):
            print(i + 1, name, flush=True)

