"""Check the trial matrix and distinguish route changes from physical contact changes."""

import argparse
import json
from pathlib import Path

import torch

from crocoddyl_batched_mpc.lie import quaternion_matrix


def analyze(path):
    report = json.loads(path.read_text())
    trace = torch.load(path.with_suffix(".pt"), map_location="cpu", weights_only=True)
    assert report["tag"] == path.stem
    ms = trace["ms"]
    routes = trace["routes"]
    assert len(ms) == report["total_ticks"] and torch.isfinite(ms).all() and (ms > 0).all()
    # Lazy branches may capture much later than tick zero. Do not remove these stalls.
    report["over_20ms"] = int((ms > 20).sum())
    report["mean_ms"] = float(ms.mean())
    for j, row in enumerate(report["rows"]):
        n = row["ticks"]
        assert torch.equal(trace["live"][:, j], torch.arange(len(ms)) < n)
        r = routes[:n, j]
        assert torch.bincount(r, minlength=5).tolist() == list(row["routes"].values())
        family = r >= 2
        valid = (r[1:] != 4) & (r[:-1] != 4)
        swap = valid & (family[1:] != family[:-1])
        contact = trace["mask"][:n, j].diff(dim=0).any(1)
        torque = trace["tau"][:n, j].diff(dim=0).abs().amax(1)
        rotation = quaternion_matrix(trace["q"][:n, j])
        angle = (rotation.diff(dim=0).norm(dim=(1, 2)) / (8**0.5)).clamp_max(1).asin().rad2deg() * 2

        def stats(which):
            return dict(
                count=int(which.sum()),
                max_tau_Nm=float(torque[which].max()) if which.any() else None,
                max_angle_deg=float(angle[which].max()) if which.any() else None,
            )

        row["backend_switch"] = stats(swap)
        row["backend_switch_same_contact"] = stats(swap & ~contact)
        row["steady_backend_same_contact"] = stats(valid & ~contact & ~swap)
        fail = trace["failed"][:n, j].nonzero()
        row["first_failure"] = int(fail[0]) if len(fail) else None
        if row["passed"]:
            assert row["first_failure"] is None and row["usable"] == 1 and not row["fallback"]
            assert row["fixed_anchor_mm"] == 0 and row["max_drift_mm"] <= 10
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    trials = [
        analyze(args.folder / f"{mode}{h}_{task}.json")
        for task in ("feet", "walk")
        for h in (5, 10)
        for mode in ("hybrid", "nonlinear")
    ]
    args.out.write_text(json.dumps(trials, indent=2, allow_nan=False) + "\n")
    for t in trials:
        print(
            t["tag"],
            t["passed"],
            round(t["median_ms"], 2),
            round(t["p95_ms"], 2),
            [(r["recovered"], r["first_failure"], r["first_reject"]) for r in t["rows"]],
        )
    if not all(t["passed"] for t in trials):
        raise SystemExit("N2 acceptance failed. See individual rows.")


if __name__ == "__main__":
    main()
