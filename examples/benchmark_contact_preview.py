"""Standalone paired CUDA benchmark on frozen L1.3 contact previews."""

import argparse
import hashlib
import json
import math
import random
import statistics
import time
from pathlib import Path

import torch

from crocoddyl_batched_mpc.contact_preview import ContactPreviewMPC
from crocoddyl_batched_mpc.models.go2_walk import Go2WalkMPC

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs/benchmarks/go2_l13_2026-12-18/eight.pt"
SHA = "20ae3ea424e13e21bdb7214b75050178ae552adf3d2b95a3ee24897edeff0639"
STAGES = ("inputs", "maps", "build", "qp", "verify", "output")
TICKS = (62, 96, 118, 208, 256, 398, 540, 697)


def frozen():
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SHA:
        raise ValueError("snapshot hash mismatch")
    cases = torch.load(SOURCE, map_location="cpu", weights_only=True)
    if len(cases) != len(TICKS):
        raise ValueError("unexpected snapshot count")
    return cases


def make_case(case, b, t, device):
    if b % 8 or b < 8 or not 2 <= t <= 30:
        raise ValueError("invalid batch or horizon")
    x, r, a, m, p = case
    return tuple(
        z.repeat(b // 8, *([1] * (z.ndim - 1))).to(device)
        for z in (x, r[:, : t + 1], a[:, :t], m[:, :t], p[:, :t])
    )


def summarize(samples, b):
    def stats(values):
        return dict(
            mean=statistics.mean(values),
            median=statistics.median(values),
            p95=sorted(values)[math.ceil(0.95 * len(values)) - 1],
        )

    parts = {k: stats([s[k] for s in samples]) for k in STAGES}
    plain = stats([s["plain_ms"] for s in samples])
    timed = stats([s["profile_ms"] for s in samples])
    total = sum(x["mean"] for x in parts.values())
    for x in parts.values():
        x["share_pct"] = 100 * x["mean"] / total
    good = sum(s["usable"] for s in samples)
    return dict(
        batch=b,
        calls=len(samples),
        plain_ms=plain,
        profile_ms=timed,
        profile_delta_pct=100 * (timed["mean"] / plain["mean"] - 1),
        parts_ms=parts,
        bottleneck=max(parts, key=lambda k: parts[k]["mean"]),
        usable=good,
        attempted=b * len(samples),
        rows_s=b * 1000 / plain["mean"],
        usable_s=good * 1000 / (plain["mean"] * len(samples)),
    )


def measure(base, cases, t, repeats):
    device = base.device
    b = base.batch_size
    solver = ContactPreviewMPC(base, t)
    inputs = [make_case(c, b, t, device) for c in cases]
    stages = {k: torch.cuda.Event(enable_timing=True) for k in ("start", *STAGES)}

    def mark(name):
        stages[name].record()

    def sync():
        torch.cuda.synchronize(device)

    for event in stages.values():
        event.record()
    for case in inputs[:2]:
        solver.reset()
        solver.compute(*case, mark=mark)
    sync()
    torch.cuda.reset_peak_memory_stats(device)
    samples = []
    for rep in range(repeats):
        for j in range(len(inputs)):
            i = j if rep % 2 == 0 else len(inputs) - 1 - j
            sample = dict(tick=TICKS[i], repeat=rep, profile_first=bool((j + rep) % 2))
            outputs = []
            for profile in (sample["profile_first"], not sample["profile_first"]):
                solver.reset()
                sync()
                start = time.perf_counter()
                if profile:
                    mark("start")
                action, res = solver.compute(*inputs[i], mark=mark if profile else None)
                if profile:
                    mark("output")
                sync()
                sample["profile_ms" if profile else "plain_ms"] = (
                    time.perf_counter() - start
                ) * 1000
                if profile:
                    prev = stages["start"]
                    for name in STAGES:
                        sample[name] = prev.elapsed_time(stages[name])
                        prev = stages[name]
                outputs.append(
                    (action, res.status, res.xs, res.us, res.cost, res.iterations, res.usable)
                )
            for left, right in zip(*outputs):
                torch.testing.assert_close(left, right, atol=0, rtol=0, equal_nan=True)
            sample["usable"] = int(res.usable.sum())
            sample["success"] = int(res.success.sum())
            samples.append(sample)
    return dict(
        nodes=t,
        peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20,
        **summarize(samples, b),
        samples=samples,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--repeats", type=int, default=2)
    args = p.parse_args()
    if args.repeats < 1:
        p.error("positive repeats required")
    torch.set_num_threads(1)
    torch.cuda.set_device(args.device)
    cases = frozen()
    plan = [(b, t) for b in (8, 32, 128) for t in (2, 5, 10, 20, 30)]
    random.Random(37).shuffle(plan)
    bases = {b: Go2WalkMPC(b, device=args.device) for b in (8, 32, 128)}
    data = dict(
        snapshot_sha256=SHA,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(args.device),
        repeats=args.repeats,
        qp_iterations=bases[8].qp_iterations,
        dt=bases[8].dt,
        results=[],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for b, t in plan:
        result = measure(bases[b], cases, t, args.repeats)
        data["results"].append(result)
        print(
            b,
            t,
            round(result["plain_ms"]["mean"], 2),
            result["bottleneck"],
            [round(z["mean"], 2) for z in result["parts_ms"].values()],
            result["usable"],
            flush=True,
        )
        tmp = args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
        tmp.replace(args.output)
    print("PASS", len(plan))


if __name__ == "__main__":
    main()
