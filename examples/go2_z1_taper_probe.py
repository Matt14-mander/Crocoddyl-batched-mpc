"""Isolate the effect of ramping the new body target into the uncovered tail."""

import json
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import go2_z1_consistent_probe as probe
import numpy as np


def ramp(pl, ref, seed, cut):
    # Only seed generation sees the ramp. The solver sees the full target.
    times = np.arange(len(ref.times))
    s = np.clip((times - cut) / (len(times) - 1 - cut), 0, 1)
    blend = s**3 * (10 - 15 * s + 6 * s**2)
    com = ref.com_positions.copy()
    poses = ref.base_poses.copy()
    for k in range(cut, len(times)):
        q = ref.nominal_states[k, :25]
        com[k, :2] += (1 - blend[k]) * (pl.robot.evaluate(q).com[:2] - com[k, :2])
        poses[k, :2, 3] += (1 - blend[k]) * (q[:2] - poses[k, :2, 3])
    return original(pl, replace(ref, com_positions=com, base_poses=poses), seed, cut)


original = probe.consistent
if __name__ == "__main__":
    out = Path(sys.argv[1])
    with patch.object(probe, "consistent", ramp):
        probe.main(out)
    config = out / "config.json"
    meta = json.loads(config.read_text())
    meta.update(consistent_variant="quintic ramp", ramp=probe.p.digest(Path(__file__).read_bytes()))
    config.write_text(json.dumps(meta, indent=2))
