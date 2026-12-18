"""Classify rejected predictions on saved snapshots outside the timed benchmark."""

import argparse
import json
from pathlib import Path

import torch
from benchmark_go2_l13 import truncate

from crocoddyl_batched_mpc.contact_preview import ContactPreviewMPC
from crocoddyl_batched_mpc.models.go2_walk import Go2WalkMPC


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshots", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = torch.load(args.snapshots, map_location=args.device, weights_only=True)
    tracker = Go2WalkMPC(8, device=args.device)
    physics = tracker._physics
    feet = []

    def record(*values):
        result = physics(*values)
        feet.append(result[2][..., 2])
        return result

    tracker._physics = record
    summary = []
    for t in (10, 20, 30):
        solver = ContactPreviewMPC(tracker, t)
        checks = []
        for snapshot in cases:
            feet.clear()
            solver.reset()
            inputs = truncate(snapshot, t)
            _, result = solver.compute(*inputs)
            active = inputs[3].repeat_interleave(6, -1)
            limits = tracker.constraints
            violation = (
                solver.forces.flatten(2) @ limits.force_matrix.T - limits.force_bound * active
            )
            force = (violation > 1e-7).any(-1)
            ground = (torch.stack(feet, 1) < -0.002).any(-1)
            if ((force | ground).any(1) & result.usable).any():
                raise RuntimeError("validation mismatch")
            checks.append(
                torch.stack(
                    (~result.usable, force.any(1), ground.any(1), (force | ground).any(1)), 1
                )
            )
        bad, f, g, both = torch.cat(checks).sum(0).tolist()
        summary.append(
            dict(
                nodes=t,
                total=8 * len(cases),
                rejected=bad,
                force_violation=f,
                ground_violation=g,
                overlap=f + g - both,
                other=bad - both,
            )
        )
    print(summary)
    args.output.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
