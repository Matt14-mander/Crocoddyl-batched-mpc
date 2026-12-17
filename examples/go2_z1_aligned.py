"""Aligned 1s dwell and 3s return; focus on preselected challenge pairs."""

import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import go2_z1_loaded_loop as driver
import torch

if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    pairs = [(300, 1.0), (200, 3.0), (300, 1.5), (200, 3.5)]
    cases = [
        ("BC", -60, "shift", 5),
        ("BC", -60, "shift", 100),
        ("SC", -60, "shift", 5),
        ("BC", -60, "shift", 3),
        ("BC", -60, "nominal", 3),
        ("BC", -60, "consistent", 3),
    ]
    cfg = driver.p.verify(driver.p.load_go2_arm())
    cfg.update(pairs=pairs, cases=cases, script=driver.p.digest(Path(driver.__file__).read_bytes()))
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context("fork")) as pool:
        list(pool.map(driver.group, [(out, d, m, cases) for d, m in pairs]))
