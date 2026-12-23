import numpy as np


def report(rows):
    heights = np.array([r["z"] for r in rows])
    loads = np.array([r["normal"] for r in rows])
    lifted = np.zeros(4, bool)
    counts = np.zeros(4, int)
    for z, f in zip(heights, loads):
        lifted |= (z > .03) & (f < 1.)
        landed = lifted & (f > 5.) & (z < .01)
        counts += landed
        lifted[landed] = False
    return dict(ticks=len(rows), final=rows[-1]["xyz"], min_z=min(r["xyz"][2] for r in rows),
                peak=heights.max(0).tolist(), cycles=counts.tolist(),
                nonfoot=sum(r["other"] for r in rows))
