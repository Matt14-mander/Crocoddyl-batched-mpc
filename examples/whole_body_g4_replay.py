"""Run only the frozen G4 arm of H1. Leave the original archive untouched."""

import sys
from pathlib import Path

from go2_z1_b92f2e_capture import lock, read, sha, workers
from go2_z1_b92f2h1 import configuration, execute


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    cfg = configuration()
    lock(out / "config.json", cfg)
    tasks = []
    for c in cfg["jobs"]:
        dest = out / c["name"] / "G4"
        path = dest / "done.json"
        if path.exists() and all(sha(dest / f) == v for f, v in read(path).items()):
            continue
        tasks.append((c, "G4", 5, dest))
    workers(tasks, execute)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
