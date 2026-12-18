"""N5.0: paired, synchronized rolling MPC latency and optional CUDA stage tracing."""

import argparse
import json
import time
from copy import copy
from pathlib import Path

import torch

from crocoddyl_batched_mpc.models.go2_impact import with_impacts
from crocoddyl_batched_mpc.models.go2_multistep import build_multistep
from crocoddyl_batched_mpc.models.go2_rolling import RollingMPC


def make(batch):
    cases = [(g, 0.6, 1.0, w) for w in (1.5, 0.0, 3.0) for g in ("walk", "trot")]
    grid = [cases[i % 6] for i in range(batch)]
    plan, z = build_multistep(20, grid, "cuda")
    ctrl = RollingMPC(with_impacts(plan), z, ["reference"] * batch)
    return ctrl, plan.x_init[:, 0].clone(), grid


def measure(ctrl, x, budget, trace=None):
    # apply() replaces the cached tensors. Clone mutable cache outside timed region.
    c = copy(ctrl)
    for key in ("age", "xs", "us"):
        value = getattr(ctrl, key)
        if value is not None:
            setattr(c, key, value.clone())
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    allocated = torch.cuda.memory_allocated()
    t = time.perf_counter_ns()
    begin_cpu = time.process_time_ns()
    r, stats, accepted = c.propose(x, budget)
    y, valid, backup = c.apply(x, r)
    torch.cuda.synchronize()
    elapsed = (time.perf_counter_ns() - t) / 1e6
    host = (time.process_time_ns() - begin_cpu) / 1e6
    peak = torch.cuda.max_memory_allocated()
    mask = c.plan.dynamics_at(ctrl.k).contact_mask
    nxt = c.plan.dynamics_at(ctrl.k + 1).contact_mask
    phase = "landing" if (nxt & ~mask).any() else "release" if (mask & ~nxt).any() else "swing"
    row = dict(
        k=ctrl.k,
        budget=budget,
        phase=phase,
        batch=len(x),
        wall_ms=elapsed,
        process_cpu_ms=host,
        peak_allocated_MiB=peak / 2**20,
        extra_allocated_MiB=(peak - allocated) / 2**20,
        accepted=accepted.tolist(),
        fresh=r.feasible.tolist(),
        valid=valid.tolist(),
        backup=backup.tolist(),
        restored=stats["restored"].tolist(),
        qp_failures=stats["qp_failures"].tolist(),
        cost=r.cost.tolist(),
    )
    if trace is not None:
        row["stages"] = trace.results()
    return row, c, y, (r, stats, accepted, y, valid, backup)


def verify(ref, other):
    result = {}

    def check(name, a, b):
        if a.dtype.is_floating_point:
            result[name] = float((a - b).abs().max())
        torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)

    for key in vars(ref[0]):
        check(key, getattr(ref[0], key), getattr(other[0], key))
    for key in ref[1]:
        check(key, ref[1][key], other[1][key])
    for name, a, b in zip(("accepted", "next", "valid", "backup"), ref[2:], other[2:], strict=True):
        check(name, a, b)
    return result


def run(folder, batch, ticks, budgets, profile):
    torch.set_num_threads(1)
    folder.mkdir(parents=True, exist_ok=False)
    c, x, grid = make(batch)
    meta = dict(
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(),
        precision=str(x.dtype),
        grid=grid,
        ticks=ticks,
        budgets=budgets,
        profile=profile,
    )
    (folder / "meta.json").write_text(json.dumps(meta, indent=2))

    def save(tag, row):
        (folder / (tag + ".json")).write_text(json.dumps(row, indent=2, allow_nan=False))
        print(tag, round(row["wall_ms"], 2), sum(row["fresh"]), flush=True)

    warm, c, x, _ = measure(c, x, 8)
    save("bootstrap", warm)
    if not all(warm["fresh"]):
        raise RuntimeError("infeasible bootstrap")
    for k in range(1, ticks + 1):
        order = budgets if k % 2 else budgets[::-1]
        for b in order:
            raw, nxt, y, reference = measure(c, x, b)
            save(f"k{k}_b{b}", raw)
            if b == 4:
                advance = (nxt, y)
                if not all(raw["valid"]):
                    raise RuntimeError("invalid rollout")
            if k in profile:
                from examples.go2_n50_trace import StageTrace

                with StageTrace() as trace:
                    timed, _, _, output = measure(c, x, b, trace)
                timed["error"] = verify(reference, output)
                save(f"trace_k{k}_b{b}", timed)
        c, x = advance


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--batch", type=int, default=6)
    parser.add_argument("--ticks", type=int, choices=range(1, 10), default=5)
    parser.add_argument("--budgets", type=int, nargs="+", default=[4, 8])
    parser.add_argument("--profile", type=int, nargs="*", default=[3])
    args = parser.parse_args()
    if args.batch < 1 or 4 not in args.budgets or min(args.budgets) < 1:
        parser.error("require a positive batch, positive QP counts and the 4-QP rollout")
    run(args.folder, args.batch, args.ticks, args.budgets, args.profile)
