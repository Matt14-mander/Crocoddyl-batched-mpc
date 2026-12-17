"""Orientation references and locked B8.5 design."""
from dataclasses import replace
from pathlib import Path
import json
import numpy as np

OLD=Path(__file__).resolve().parents[1]/"docs/benchmarks/go2_z1_b84_2026-12-17"


def orient(ref, envelope, pitch, roll):
    from scipy.spatial.transform import Rotation
    base=ref.base_poses.copy()
    angles=np.column_stack((pitch*envelope,roll*envelope))
    base[:,:3,:3]=base[:,:3,:3] @ Rotation.from_euler("YX",angles,degrees=True).as_matrix()
    return replace(ref,base_poses=base)


def design(mode,pitch=0,roll=0):
    jobs=[]
    failed=json.loads((OLD/"summary.json").read_text())["groups"]["failed"]
    for c in json.loads((OLD/"regression.json").read_text())["jobs"]:
        if mode in ("diagnosis","pitch","roll") and c["name"] not in failed:
            continue
        if mode=="diagnosis":
            variants={"zero":[0,0]}
        elif mode=="pitch":
            variants={f"p{p}":[p,0] for p in (-2,2,-4,4,-6,6)}
        elif mode=="roll":
            variants={f"r{r}":[pitch,r] for r in (-2,2,-4,4)}
        elif mode=="regression":
            variants={"zero":[0,0],"pitch":[pitch,0],"both":[pitch,int(np.sign(c["dy"]))*roll]}
        else:
            raise ValueError(mode)
        if len(jobs)%2:
            variants=dict(reversed(list(variants.items())))
        jobs.append(dict(c,angles=variants))
    return jobs

