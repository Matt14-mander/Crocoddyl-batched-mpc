"""Exploratory sweep only. Never used to score the preselected XY policy."""
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from go2_z1_b83 import block, torch
from phase_b83 import paired


if __name__ == "__main__":
    root = Path(sys.argv[1])
    root.mkdir(parents=True)
    torch.set_num_threads(1)
    jobs = []
    for c in paired("paired"):
        if c["d"] == 255 and c["kg"] == 3.25 and abs(c["dy"]) == 60:
            for b in (4, 8, 12, 14, 16, 17, 18, 20):
                y = -b if c["dy"] > 0 else b
                jobs.append(dict(c, name=c["name"] + f"_shift{y}", xy={"probe": [-120, y]}))
    (root / "jobs.json").write_text(json.dumps(jobs, indent=2))
    with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context("fork")) as pool:
        for name in pool.map(block, [(root, c) for c in jobs]):
            print(name, flush=True)

