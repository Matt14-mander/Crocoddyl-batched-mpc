"""Choose one common pitch and a signed lateral roll before regression."""

import json
from pathlib import Path
from statistics import mean
import sys


def select(rows, axis):
    # For roll compare the two mirrored signs on eccentric cases only.
    scores = {}
    for angle in (-2, 2, -4, 4, -6, 6) if axis == "pitch" else (-2, 2, -4, 4):
        if axis == "pitch":
            group = [r for r in rows if r["pitch"] == angle]
        else:
            group = [
                r
                for r in rows
                if r["dy"] and r["roll"] == angle * (1 if r["dy"] > 0 else -1)
            ]
        if len(group) != (15 if axis == "pitch" else 12):
            raise ValueError("Incomplete sweep")
        scores[angle] = (
            sum(r["ok"] for r in group),
            sum(r["accepted"] for r in group),
            -mean(r["J3_Nm"] for r in group),
            -abs(angle),
        )
    return max(scores, key=scores.get), scores


if __name__ == "__main__":
    import numpy as np

    root = Path(sys.argv[1])
    rows = []
    for c in json.loads((root / "config.json").read_text())["jobs"]:
        for variant, (pitch, roll) in c["angles"].items():
            p = root / c["name"] / variant / f'BC_{c["xy"][0]}_shift_5.json'
            r = json.loads(p.read_text())
            with np.load(p.with_suffix(".npz")) as z:
                peak = float(np.abs(z["tau"][:, -4]).max())
            rows.append(
                dict(
                    pitch=pitch,
                    roll=roll,
                    dy=c["dy"],
                    ok=int(r["complete"]),
                    accepted=r["accepted"],
                    J3_Nm=peak,
                )
            )
    choice, scores = select(rows, sys.argv[2])
    print(scores)
    print(choice)
    (root / "choice.txt").write_text(str(choice))
