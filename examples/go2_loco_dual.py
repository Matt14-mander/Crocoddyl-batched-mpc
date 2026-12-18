"""Launch two independent, synchronized Isaac Lab SAC throughput workers on one host."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def aggregate(rows):
    if len(rows) != 2 or {r["device"] for r in rows} != {"cuda:0", "cuda:1"}:
        raise ValueError("two different CUDA devices required")
    for k in ("envs", "steps", "sac_updates", "batch_size", "transfer", "mpc_dt", "policy_dt"):
        if rows[0][k] != rows[1][k]:
            raise ValueError(f"unequal workload {k}")
    start = min(r["start"] for r in rows)
    end = max(r["start"] + r["seconds"] for r in rows)
    overlap = min(r["start"] + r["seconds"] for r in rows) - max(r["start"] for r in rows)
    if overlap <= 0:
        raise ValueError("workers did not overlap")
    total = sum(r["envs"] * r["steps"] for r in rows)
    good = sum(r["envs"] * r["steps"] - r["failed"] - r["timeouts"] for r in rows)
    return dict(
        seconds=end - start,
        overlap_s=overlap,
        transitions_s=total / (end - start),
        nonterminal_s=good / (end - start),
        solves_s=sum(r["solves"] for r in rows) / (end - start),
        independent_learners=True,
        ranks=rows,
    )


def run(args):
    script = Path(__file__).with_name("go2_loco_bench.py")
    for n in args.envs:
        folder = args.output / f"per_gpu_{n}"
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node=2",
            str(script),
            "--headless",
            "--distributed",
            "--transfer",
            "--integration",
            str(args.integration.resolve()),
            "--output",
            str(folder.resolve()),
            "--envs",
            str(n),
            "--steps",
            str(args.steps),
            "--updates",
            str(args.updates),
            "--batch",
            str(args.batch),
        ]
        if args.dry_run:
            print(json.dumps(cmd))
            continue
        folder.mkdir(parents=True)
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        subprocess.run(cmd, env=env, check=True)
        result = aggregate([json.loads((folder / f"rank{i}.json").read_text()) for i in range(2)])
        (folder / "combined.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--integration", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--envs", nargs="+", type=int, default=[32, 128, 256, 400])
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--updates", type=int, default=1)
    p.add_argument("--batch", type=int, default=16384)
    p.add_argument("--dry-run", action="store_true")
    run(p.parse_args())
