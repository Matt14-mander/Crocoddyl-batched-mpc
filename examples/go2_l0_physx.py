"""Locomotion L0 short PhysX throughput probe for the existing feedback environment."""

import argparse, json, time, sys
from pathlib import Path
from isaaclab.app import AppLauncher


def run(args):
    import torch
    import gymnasium as gym

    sys.path.insert(0, str(args.integration / "source/RL_Bezier_MPC"))
    from RL_Bezier_MPC.envs import Go2AugMPCEnvCfg

    cfg = Go2AugMPCEnvCfg()
    cfg.sim.device = args.device
    cfg.seed = 37
    n = cfg.scene.num_envs = args.rows
    env = gym.make("Isaac-Go2-AugMPC-Direct-v0", cfg=cfg).unwrapped
    try:
        obs, _ = env.reset(seed=37)
        ids = torch.arange(n, device=env.device)
        for i in range(args.steps + 4):
            if i == 4:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                first = env.solve_count
                decisions = 0
            state = env._state()
            a = torch.zeros(n, 4, device=env.device)
            a[:, 0] = torch.where(
                (env.commands[:, 1] > 0.0045)
                & (env.commands[:, 0] - state[:, 0] > 0.03),
                1.0,
                -1.0,
            )
            a[:, 3] = 0.25 * torch.sin(0.2 * i + ids.float())
            obs, reward, term, trunc, info = env.step(a)
            t = info["transition"]
            assert torch.equal(t["identity"][:, 0], ids) and torch.equal(
                t["actions"], a
            )
            assert not t["terminated_failure"].any()
            assert t["mpc_ticks"] == (12 if i % 2 else 13)
            assert all(
                torch.isfinite(x).all()
                for x in (obs["policy"], reward, t["mpc_health"])
            )
            if i >= 4:
                decisions += int(
                    (t["applied_cycle_request"] == t["identity"]).all(-1).sum()
                )
            if i % 8 == 3:
                print("step", i + 1, flush=True)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        ticks = env.solve_count - first
        report = dict(
            envs=n,
            steps=args.steps,
            sim_s=args.steps * env.step_dt,
            elapsed_s=elapsed,
            transitions_s=n * args.steps / elapsed,
            mpc_batch_ticks=ticks,
            mpc_rows_s=n * ticks / elapsed,
            applied_cycle_requests=decisions,
            cycle_requests_s=decisions / elapsed,
            torch_peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
            device=torch.cuda.get_device_name(),
        )
        args.output.write_text(json.dumps(report, indent=2))
        print(report, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--integration", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--rows", type=int, default=8)
    p.add_argument("--steps", type=int, default=24)
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    launcher = AppLauncher(args)
    try:
        run(args)
    finally:
        launcher.app.close()
