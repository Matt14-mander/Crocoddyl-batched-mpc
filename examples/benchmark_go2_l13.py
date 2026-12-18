"""Replay identical eight-row PhysX snapshots, without simulator, on CUDA."""

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import torch

from crocoddyl_batched_mpc.contact_preview import ContactPreviewMPC
from crocoddyl_batched_mpc.models.go2_walk import Go2WalkMPC


def truncate(snapshot, n):
    x, r, a, m, p = snapshot
    if not 2 <= n <= m.shape[1]:
        raise ValueError("snapshot too short")
    return x, r[:, : n + 1], a[:, :n], m[:, :n], p[:, :n]


def check_isolation(tracker, snapshots):
    """Perturb one row at a time with a different measured problem and reset its history."""
    m = ContactPreviewMPC(tracker, 5)
    cases = [truncate(s, 5) for s in snapshots]
    deltas = []
    for i, case in enumerate(cases):
        m.reset()
        m.compute(*case)
        initial = m.warm.clone()
        control, baseline = m.compute(*case)
        forces, warm = m.forces.clone(), m.warm.clone()
        other = cases[(i + 3) % len(cases)]
        modified = [t.clone() for t in case]
        for dst, src in zip(modified, other):
            dst[i].copy_(src[i])
        m.warm.copy_(initial)
        selected = torch.arange(tracker.batch_size, device=tracker.device) == i
        m.reset(selected)
        changed, trial = m.compute(*modified)
        if not (baseline.usable & trial.usable).all():
            raise RuntimeError("unusable five-node replay")
        for left, right in (
            (baseline.status, trial.status),
            (baseline.us, trial.us),
            (baseline.xs, trial.xs),
            (forces, m.forces),
            (warm, m.warm),
        ):
            torch.testing.assert_close(left[~selected], right[~selected], rtol=0, atol=0)
        deltas.append(float((changed[i] - control[i]).abs().max()))
    if min(deltas) < 1e-6:
        raise RuntimeError("ineffective control perturbation")
    return dict(unchanged_peer_rows=56, selected_max_torque_delta_Nm=deltas)


def benchmark(tracker, snapshots, n, repeats):
    batch = tracker.batch_size
    m = ContactPreviewMPC(tracker, n)
    cases = [truncate(s, n) for s in snapshots]

    def sync():
        torch.cuda.synchronize(tracker.device)

    # Disjoint snapshots. Clear the previous solution outside each timed call.
    for c in cases[:2]:
        m.reset()
        m.compute(*c)
    sync()
    torch.cuda.reset_peak_memory_stats(tracker.device)
    timings = []
    counts = []
    for _ in range(repeats):
        for c in cases:
            m.reset()
            sync()
            start = time.perf_counter()
            _, result = m.compute(*c)
            sync()
            timings.append((time.perf_counter() - start) * 1000)
            counts.append(int(result.usable.sum()))
    total = len(timings) * batch
    return dict(
        nodes=n,
        batch=batch,
        calls=len(timings),
        median_ms=statistics.median(timings),
        p95_ms=sorted(timings)[math.ceil(0.95 * len(timings)) - 1],
        mean_ms=statistics.mean(timings),
        solves_s=1000 * total / sum(timings),
        usable_s=1000 * sum(counts) / sum(timings),
        usable=sum(counts),
        attempted=total,
        usable_per_call=counts,
        peak_torch_mib=torch.cuda.max_memory_allocated(tracker.device) / 2**20,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("snapshots", type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    snapshots = torch.load(args.snapshots, map_location=args.device, weights_only=True)
    if len(snapshots) != 8 or args.repeats < 1:
        raise ValueError("expected eight snapshots and positive repeats")
    tracker = Go2WalkMPC(8, device=args.device)
    isolation = check_isolation(tracker, snapshots)
    print(isolation, flush=True)
    results = []
    for n in (2, 5, 10, 20, 30):
        row = benchmark(tracker, snapshots, n, args.repeats)
        print(row, flush=True)
        results.append(row)
    args.output.write_text(
        json.dumps(
            dict(
                device=torch.cuda.get_device_name(args.device),
                torch=torch.__version__,
                isolation=isolation,
                repeats=args.repeats,
                results=results,
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
