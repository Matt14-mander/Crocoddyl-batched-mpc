"""Re-evaluate locked, reloaded teacher clones on all 75 development cases."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import json
import multiprocessing
import torch
from go2_z1_b91 import p, block
from phase_b92b import DATA, RULE, read, sha


if __name__ == "__main__":
    torch.set_num_threads(1)
    root, dest = map(Path, sys.argv[1:])
    cfg = read(root / "config.json")
    if cfg["dataset"] != sha(DATA / "bc.npz") or cfg["rule"] != sha(RULE):
        raise ValueError("input mismatch")
    for k, h in cfg["scripts"].items():
        if h != sha(Path(__file__).parent / k):
            raise ValueError(k)
    for k, h in cfg["checkpoints"].items():
        if h != sha(root / (k + ".pt")):
            raise ValueError(k)
    protocol = p.verify(p.load_go2_arm())
    for k in ("baseline", "manifest", "settings", "versions", "model"):
        if json.loads(json.dumps(protocol[k])) != cfg["protocol"][k]:
            raise ValueError(k)
    dest.mkdir(parents=True)
    (dest / "config.json").write_bytes((root / "config.json").read_bytes())
    with ProcessPoolExecutor(8, mp_context=multiprocessing.get_context("fork")) as pool:
        for i, name in enumerate(pool.map(block, [(dest, c) for c in cfg["jobs"]])):
            print(i + 1, name, flush=True)
