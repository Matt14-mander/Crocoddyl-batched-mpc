"""B8.4 height intervention; no change to the B8.3 XY policy."""
import json
from pathlib import Path
from phase_b83 import OLD as B82

OLD=B82.parents[0]/"go2_z1_b83_2026-12-17"
GRID=(0,-10,10,-20,20,-30,30)


def design(mode, height=None):
    prior=json.loads((OLD/"paired.json").read_text())
    failed=json.loads((OLD/"summary.json").read_text())["groups"]["failed"]
    jobs=[]
    for c in prior["jobs"]:
        name=c["name"]
        if mode=="scan":
            if name not in failed:
                continue
            zz=GRID
        elif mode=="regression":
            if height not in GRID[1:]:
                raise ValueError(height)
            zz=(0,height) if len(jobs)%2 else (height,0)
        else:
            raise ValueError(mode)
        jobs.append(dict(name=name,expected=c["expected"],kg=c["kg"],d=c["d"],dy=c["dy"],
                         xy=c["xy"]["xy"],heights=list(zz)))
    return jobs

