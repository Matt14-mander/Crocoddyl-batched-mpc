"""Headless PhysX throughput. Scripted workload, no navigation quality claims."""

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher


def run(args):
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    sys.path.insert(0, str(args.integration / "source/RL_Bezier_MPC"))
    from go2_loco_env import Go2FlightEnv
    from go2_loco_sac import SACProbe
    from RL_Bezier_MPC.envs import Go2AugMPCEnvCfg

    cfg = Go2AugMPCEnvCfg()
    cfg.seed = 37 + args.rank
    cfg.sim.device = args.device
    cfg.scene.num_envs = args.envs
    cfg.action_space = 10
    cfg.observation_space = 59
    env = Go2FlightEnv(cfg, args.transfer)
    try:
        obs, _ = env.reset(seed=cfg.seed)
        x = obs["policy"]
        assert x.shape == (args.envs, 59)
        dev = x.device

        def sync():
            torch.cuda.synchronize(dev)

        a = torch.zeros(args.envs, 10, device=dev)
        a[:, 6:] = 1
        for _ in range(args.warmup):
            obs, *_ = env.step(a)
        learner = SACProbe(dev) if args.updates else None
        losses = []
        sync()
        print("LOCO ready", args.envs, flush=True)
        torch.cuda.reset_peak_memory_stats(dev)
        env.counts.zero_()
        p0, s0 = env.physics_ticks, env.solve_count
        ids = torch.arange(args.envs, device=dev)
        rows = []
        sync()
        if args.distributed:
            args.output.with_suffix(".ready").touch(exist_ok=False)
            deadline = time.monotonic() + 600
            while not (args.output.parent / f"rank{1 - args.rank}.ready").exists():
                if time.monotonic() > deadline:
                    raise TimeoutError("peer failed to warm up")
                time.sleep(0.05)
        start = time.perf_counter()
        for i in range(args.steps):
            a[:, 6:] = 1
            a[:, 0] = 0.03
            period = 10 if args.transfer else 4
            if i % period == 0:
                a[ids, 6 + (ids + i // period) % 4] = -1
            old = obs["policy"].clone()
            obs, r, done, trunc, _ = env.step(a)
            rows.append(
                (old, a.clone(), r.clone(), obs["policy"].clone(), done.clone(), trunc.clone())
            )
            if learner:
                replay = [torch.cat(z) for z in zip(*rows)]
                for _ in range(args.updates):
                    losses.append(learner.update(replay, args.batch))
        sync()
        elapsed = time.perf_counter() - start
        batch = [torch.cat(z) for z in zip(*rows)]
        if not all(torch.isfinite(z).all() for z in batch):
            raise ValueError("nonfinite transitions")
        if losses and not torch.isfinite(torch.stack(losses)).all():
            raise ValueError("nonfinite learner")
        n = args.envs
        inj, usable, flight, unloaded, landings = env.counts.tolist()
        solves = (env.solve_count - s0) * n
        physics = (env.physics_ticks - p0) * n
        failures = int(batch[4].sum())
        info = dict(
            rank=args.rank,
            device=str(dev),
            start=start,
            sac_updates=len(losses),
            batch_size=args.batch if learner else None,
            transfer=args.transfer,
            gpu=torch.cuda.get_device_name(dev),
            torch=torch.__version__,
            envs=n,
            steps=args.steps,
            warmup=args.warmup,
            seconds=elapsed,
            dt=cfg.sim.dt,
            mpc_dt=cfg.mpc_dt,
            policy_dt=env.step_dt,
            horizon=env.mpc.horizon,
            requests=inj,
            flight_ticks=flight,
            unloaded_ticks=unloaded,
            planned_landings=landings,
            usable=usable,
            solves=solves,
            failed=failures,
            timeouts=int(batch[5].sum()),
            nonterminal_s=(len(batch[0]) - failures - int(batch[5].sum())) / elapsed,
            transitions_s=n * args.steps / elapsed,
            mpc_s=solves / elapsed,
            physics_s=physics / elapsed,
            torch_peak_MB=torch.cuda.max_memory_allocated(dev) / 1e6,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(info, indent=2))
        print("LOCO", info, flush=True)
        torch.save([z.cpu() for z in batch], args.output.with_suffix(".pt"))
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--integration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--envs", type=int, default=8)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--transfer", action="store_true")
    parser.add_argument("--updates", type=int, default=0)
    parser.add_argument("--batch", type=int, default=16384)
    parser.add_argument("--distributed", action="store_true")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if min(args.envs, args.steps, args.batch) < 1 or min(args.warmup, args.updates) < 0:
        parser.error("invalid workload")
    args.rank = 0
    if args.distributed:
        args.rank = int(os.environ["LOCAL_RANK"])
        if int(os.environ["WORLD_SIZE"]) != 2 or args.rank not in (0, 1):
            parser.error("two local processes required")
        args.device = f"cuda:{args.rank}"
        args.output = args.output / f"rank{args.rank}.json"
    if args.output.exists() or args.output.with_suffix(".pt").exists():
        parser.error("choose a fresh output")
    launcher = AppLauncher(args)
    success = False
    try:
        run(args)
        success = True
    except Exception:
        traceback.print_exc()
    finally:
        launcher.app.close()
    if not success:
        raise SystemExit(1)
