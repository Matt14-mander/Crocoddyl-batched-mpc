"""Verify paired trajectories and summarize the finite displacement response."""

import json
import sys
from itertools import product
from pathlib import Path

import numpy as np


def analyze(path):
    records = [json.loads(r) for r in (path / "runs.jsonl").read_text().splitlines()]
    uid = {r["uid"]: r for r in records}
    old = Path(__file__).resolve().parents[1] / "docs/benchmarks/go2_z1_phase_b_2026-12-16/b0.json"
    hashes = {r["snapshot"]: r["sha"] for r in json.loads(old.read_text())["b0"]}
    channels = ("com", "base", "both")
    methods = ("BC", "SC")
    groups = list(product((100, 400, 1600), ("warm", "cold")))
    if len(records) != len(uid) or len(uid) != 756 or len(hashes) != 18:
        raise ValueError("incomplete matrix")
    with np.load(path / "trajectories.npz") as traj:
        for s, (w, t) in product(hashes, groups):
            prefix = f"{s}_{w}_{t}_"
            zero = traj[prefix + "zero_zero"]
            for m, c in [("zero", "zero"), *product(methods, channels)]:
                k = prefix + m + "_" + c
                r = uid[k]
                if (
                    r["snapshot"],
                    r["weight"],
                    r["start"],
                    r["method"],
                    r["channel"],
                    r["sha"],
                ) != (s, w, t, m, c, hashes[s]):
                    raise ValueError(k)
                if m == "zero" or not r["valid"]:
                    continue
                a = traj[s + "_" + m]
                np.testing.assert_allclose(np.linalg.norm(a), 0.015 * 5, atol=1e-12)
                diff = traj[k] - zero
                for field, xy in (("com", diff[:, :2]), ("base", diff[:, 2:4])):
                    np.testing.assert_allclose(
                        r[field]["gain"], np.vdot(a, xy) / np.vdot(a, a), atol=1e-12
                    )
                np.testing.assert_allclose(r["first_torque_Nm"], np.linalg.norm(diff[0, 4:]))

    def summarize(rows):
        valid = [r for r in rows if r["valid"] and r["converged"]]
        stats = dict(
            n=len(rows),
            valid=sum(r["valid"] for r in rows),
            converged=sum(r["converged"] for r in rows),
            both=len(valid),
        )
        if valid:
            stats.update(
                tcp_max_mm=max(r["tcp_mm"] for r in valid),
                torque_max=max(r["torque_fraction"] for r in valid),
                iters=float(np.mean([r["iterations"] for r in valid])),
            )
            if rows[0]["method"] != "zero":
                stats["first_Nm"] = float(np.median([r["first_torque_Nm"] for r in valid]))
                for f in ("base", "com"):
                    vals = [r[f]["gain"] for r in valid]
                    stats[f] = dict(
                        gain=float(np.mean(vals)),
                        min=min(vals),
                        max=max(vals),
                        rms_mm=float(np.mean([r[f]["rms_mm"] for r in valid])),
                    )
        return stats

    result = {}
    for w, t in groups:
        g = [r for r in records if r["weight"] == w and r["start"] == t]
        result[f"{w}/{t}"] = {
            c: summarize([r for r in g if r["channel"] == c]) for c in ("zero", *channels)
        }
        for m, c in product(methods, channels):
            result[f"{w}/{t}"][m + "/" + c] = summarize(
                [r for r in g if r["channel"] == c and r["method"] == m]
            )
    return result


if __name__ == "__main__":
    print(json.dumps(analyze(Path(sys.argv[1])), indent=2))
