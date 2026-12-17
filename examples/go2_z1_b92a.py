"""Run only new B9.2-A development references with the frozen solver."""

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import sys
import torch
from go2_z1_b91 import block, p
from phase_b92a import plan


if __name__ == "__main__":
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    lock = plan()
    cfg = p.verify(p.load_go2_arm())
    for k in ("baseline", "manifest", "settings", "versions", "model"):
        if json.loads(json.dumps(cfg[k])) != lock["protocol"][k]:
            raise ValueError(k)
    root.mkdir(parents=True)
    (root / "plan.json").write_text(json.dumps(lock, indent=2))
    with ProcessPoolExecutor(8, mp_context=multiprocessing.get_context("fork")) as pool:
        for i, name in enumerate(pool.map(block, [(root, c) for c in lock["jobs"]])):
            print(i + 1, name, flush=True)
