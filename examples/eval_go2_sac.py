"""L2-C deterministic first-episode comparison on the ordinary L2-A environment."""

import argparse
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher


def run(args):
    import torch
    from go2_sac_env import make_env

    from crocoddyl_batched_mpc.sac import SAC

    args.out.mkdir(parents=True, exist_ok=False)

    models = {}

    def register(name, path, initial=False):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        net = SAC(args.device)
        net.load_state_dict(ck["initial"] if initial else ck["agent"]["model"])
        models[name] = net.eval()
        return 0 if initial else ck["agent"]["updates"]

    if args.pair:
        for mark in (25000, 50000, 75000, 100000):
            for method in ("uniform", "stratified"):
                name = f"{method}_{mark}"
                updates = register(name, args.pair / f"{name}.pt")
    else:
        register("initial", args.source / "trial.pt", True)
        updates = register("trained", args.source / "sac.pt")
    count = len(models) + 2
    env = make_env(args.device, count=count * 30)
    try:
        env.reset(seed=37)
        mode = env.rows % count
        goal = 36 + 2 * ((env.rows // count) % 5)
        env.goal.copy_(goal)
        x = env._obs()
        history = []
        done = torch.zeros_like(mode, dtype=torch.bool)
        # Count actual MPC ticks where the velocity residual channel is enabled.
        ticks = torch.zeros_like(mode)
        solve = env._solve

        def instrument(state, r, a, masks, points):
            ticks.add_((env.c.index > 1) & (env.c.index < 1060))
            return solve(state, r, a, masks, points)

        env._solve = instrument
        for i in range(env.max_episode_length):
            with torch.no_grad():
                action = torch.zeros_like(env.prev)
                action[:, 2] = 1
                launch = x[:, 39] == 0
                action[:, 0] = torch.where((mode == 1) & launch, (goal - 40) / 4, 0.0)
                for j, agent in enumerate(models.values(), 2):
                    action = torch.where(
                        (mode == j)[:, None], agent.policy(x, deterministic=True)[0], action
                    )
                action[done] = 0
                ticks.zero_()
                obs, _, _, _, _ = env.step(action)
                s = env.transition
                history.append(dict(**s, residual_ticks=ticks.clone()))
                done |= s["terminated"] | s["truncated"]
                x = obs["policy"]
                if i % 20 == 0:
                    print("evaluation", i, int(done.sum()), int(s["failed"].sum()), flush=True)
                if done.all():
                    break
        torch.save(
            dict(
                data={k: torch.stack([s[k] for s in history]).cpu() for k in history[0]},
                mode=mode.cpu(),
                goal=goal.cpu(),
                updates=updates,
                labels=["fixed20", "rule", *models],
                ticks=env.solve_count,
            ),
            args.out / "episodes.pt",
        )
        print("saved", args.out, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=Path("artifacts/l2b"))
    p.add_argument("--pair", type=Path, help="Evaluate all eight frozen L2-D snapshots")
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
