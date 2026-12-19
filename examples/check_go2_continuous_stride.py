"""Continuous two-cycle Go2 stride sweep and end-to-end benchmark."""

import argparse
import json
import traceback
from pathlib import Path
from time import perf_counter

from isaaclab.app import AppLauncher


def run(args):
    import torch
    from go2_sac_env import make_env
    from report_go2_launch import validate_events

    n = args.count
    device = args.device
    args.out.mkdir(parents=True, exist_ok=True)
    env = make_env(device, count=n, continuous=True)
    try:
        env.reset(seed=37)
        goal = 36 + env.rows % 9
        env.goal.copy_(goal)
        initial = env._obs().clone()
        action = torch.zeros_like(env.prev)
        action[:, 2] = 1
        action[:, 0] = (goal - 40) / 4
        events = env.c.events.clone()
        drift = env.c.drift.clone()
        stable = env.c.stop_ticks.clone()
        get_dones = env._get_dones

        def snapshot():
            events.copy_(env.c.events)
            drift.copy_(env.c.drift)
            stable.copy_(env.c.stop_ticks)
            return get_dones()

        env._get_dones = snapshot
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        peak = 0
        invalid = torch.zeros_like(goal, dtype=torch.bool)
        for step in range(109):
            _, _, term, trunc, _ = env.step(action)
            s = env.transition
            invalid |= (s["command"][:, 0] * 1152 - goal).abs() > 1e-4
            invalid |= (
                s["failed"]
                | trunc
                | (term != (step == 108))
                | (s["fallback"] != 0)
                | (s["rejected"] != 0)
            )
            invalid |= ~s["next_obs"].isfinite().all(1) | (s["identity"][:, 1] != 0)
            if step == 0:
                action[:, 0] = 0
                graph = env.m.graph
            if env.m.graph is not graph:
                raise RuntimeError("MPC graph recaptured")
            if step in (4, 29, 59, 89, 108):
                torch.cuda.synchronize(device)
                now = perf_counter()
                if step == 4:
                    warm = now
                free, total = torch.cuda.mem_get_info(device)
                peak = max(peak, total - free)
                print(n, step + 1, round(now - start, 2), int(invalid.sum()), flush=True)
        seconds = now - warm
        if invalid.any():
            raise RuntimeError(f"invalid rows {invalid.nonzero().flatten().tolist()}")
        pos = s["next_obs"][:, 0]
        dx = (pos - initial[:, 0]) * 1000
        error = (pos * 1000 - goal).abs()
        if not s["success"].all() or not (s["completed"] == 8).all() or not (stable >= 50).all():
            raise RuntimeError("incomplete stop")
        for i in range(n):
            validate_events(
                dict(
                    events=events[i : i + 1].cpu(),
                    stop_ticks=stable[i : i + 1].cpu(),
                    drift_by_leg=drift[i : i + 1].cpu(),
                    drift=s["drift"][i : i + 1].cpu(),
                ),
                dict(landings=8, first_leg="RL", stop=True),
            )
        groups = []
        for g in range(36, 45):
            mask = goal == g
            groups.append(
                dict(
                    goal_mm=g,
                    stride_mm=g / 2,
                    n=int(mask.sum()),
                    dx_mm=float(dx[mask].mean()),
                    mae_mm=float(error[mask].mean()),
                    max_error_mm=float(error[mask].max()),
                    drift_mm=float(drift[mask].max() * 1000),
                )
            )
        passed = all(v["max_error_mm"] <= 0.5 and v["drift_mm"] <= 10 for v in groups) and all(
            a["dx_mm"] < b["dx_mm"] for a, b in zip(groups, groups[1:])
        )
        result = dict(
            envs=n,
            groups=groups,
            passed=passed,
            landings=n * 8,
            min_stable_ticks=int(stable.min()),
            stopped=n,
            rejected=0,
            fallback=0,
            mpc_ticks=env.solve_count,
            graph_reused=True,
            max_drift_mm=float(drift.max() * 1000),
            half_mae_mm=float(error[goal % 2 == 1].mean()),
            elapsed_s=now - start,
            warm_s=seconds,
            transitions_s=104 * n / seconds,
            cold_transitions_s=109 * n / (now - start),
            peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20,
            peak_reserved_mib=torch.cuda.max_memory_reserved(device) / 2**20,
            device_used_sample_mib=peak / 2**20,
            device_total_mib=total / 2**20,
        )
        torch.save(
            dict(
                goal=goal.cpu(),
                initial=initial.cpu(),
                final=s["next_obs"].cpu(),
                events=events.cpu(),
                drift=drift.cpu(),
                stable=stable.cpu(),
            ),
            args.out / f"{n}.pt",
        )
        (args.out / f"{n}.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        print("finished", n, passed, result["transitions_s"], flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, required=True, choices=[128, 256, 512])
    p.add_argument("--out", type=Path, required=True)
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    app = AppLauncher(args)
    try:
        run(args)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.app.close()
