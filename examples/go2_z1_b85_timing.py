"""Timestamp plant violations at the integrated interval end, modes at application."""

from pathlib import Path
import sys
import numpy as np
from go2_z1_boundary import read, write


def timing(r, z):
    delivered = r["deliveries"]
    plans = {p["seq"]: p for p in r["plans"]}
    if (
        len(delivered) != len(plans)
        or sum(e["accepted"] for e in delivered) != r["accepted"]
    ):
        raise ValueError("missing delivery")
    rejected = [e for e in delivered if not e["accepted"]]
    f = z["forces"]
    slack = np.minimum.reduce(
        [
            0.6 * f[:, :, 2] - np.abs(f[:, :, :2]).sum(2),
            f[:, :, 2] - 2,
            200 - f[:, :, 2],
        ]
    )
    breached = np.argwhere(slack < -1e-5)
    modes = z["modes"] == "return_to_standing"
    starts = z["applied"][modes & ~np.r_[False, modes[:-1]]]
    reject = rejected[0]["at"] if rejected else None
    breach = float(z["t"][breached[0, 0] + 1]) if len(breached) else None
    back = float(starts[0]) if len(starts) else None
    events = [
        (v, k)
        for k, v in (("force", breach), ("reject", reject), ("return", back))
        if v is not None
    ]
    return dict(
        first_force_s=breach,
        foot=("FL", "FR", "RL", "RR")[breached[0, 1]] if len(breached) else "",
        first_reject_s=reject,
        first_return_s=back,
        first_reason=(
            "|".join(plans[rejected[0]["sequence"]]["failures"]) if rejected else ""
        ),
        order=" < ".join(k for _, k in sorted(events)),
        reject_s="|".join(f'{e["at"]:.3f}' for e in rejected),
        returns_s="|".join(f"{v:.3f}" for v in starts),
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    rows = []
    for file in sorted(root.glob("*/zero/BC*.json")):
        with np.load(file.with_suffix(".npz")) as z:
            v = timing(read(file), z)
            print(
                file.parents[1].name,
                v["first_reject_s"],
                v["first_return_s"],
                v["first_force_s"],
                v["first_reason"],
            )
            rows.append(dict(name=file.parents[1].name, **v))
    write(root / "timing.csv", rows)
