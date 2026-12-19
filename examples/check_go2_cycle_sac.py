"""L2-F3-A: 255 matched trials and one interrupted row."""

import argparse
import json
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher


def run(args):
    import torch
    from go2_sac_env import make_env

    from crocoddyl_batched_mpc.cycle_sac import CycleCollector, CycleReplay

    args.out.mkdir(parents=True, exist_ok=True)
    env = make_env(args.device, count=256, continuous=True, cycles=3)
    try:
        env.reset(seed=37)
        r = env.rows
        goal = 58 + (r // 17) % 5
        delay = (r // 85) * 3
        env.goal.copy_(goal)
        replay = CycleReplay(args.device, capacity=1024)

        if args.refine:
            report = json.loads((args.out / "report.json").read_text())
            chosen = torch.tensor(
                [
                    v["dense_mm"]
                    for method in ("direct", "relative", "ranking")
                    for v in report[method]
                ],
                device=args.device,
            )
            # Eight local probes plus the nine learned optima per goal.
            low = (goal - 40 - 0.30).clamp_min(18)
            probe = low + (r % 17) * 0.05
            mm = torch.where(r % 17 < 8, probe, chosen[(r % 17 - 8).clamp_min(0), goal - 58])
            mm.clamp_(18, 22)

        def policy(obs, ids):
            a = (mm[ids] - 20) / 2 if args.refine else (ids % 17 - 8) / 8
            return torch.where(obs[:, 2] == 1, a, 0)[:, None]

        col = CycleCollector(env, policy, replay)
        env.collector = col
        active = r >= 0
        action = torch.zeros_like(env.prev)
        log = []
        final = {}
        orig = env._get_dones

        def capture():
            t, u = orig()
            for key, val in dict(
                events=env.c.events,
                stable=env.c.stop_ticks,
                drift=env.c.drift,
                stopped=env.c.stopped,
            ).items():
                if key not in final:
                    final[key] = torch.zeros_like(val)
                final[key][t | u] = val[t | u]
            return t, u

        env._get_dones = capture
        bad = torch.zeros_like(active)
        for step in range(185):
            if step == 16:
                assert col.live[-1] and not env.last_mask[-1, 2]
                watch = [
                    col.live,
                    col.total,
                    col.identity,
                    col.start,
                    col.obs,
                    col.action,
                    env.m.warm,
                    env.last_mask,
                    env.c.anchors,
                    env.c.cycle,
                    env.episode,
                ]
                peers = [v[:-1].clone() for v in watch]
                env._reset_idx(r[-1:])
                assert not col.live[-1] and col.total[-1] == 0 and not env.m.warm[-1].any()
                assert all(torch.equal(v[:-1], b) for v, b in zip(watch, peers))
                env.goal[-1] = goal[-1]
                delay[-1] = 18
            action[:, 2] = active & (step >= delay)
            _, _, t, u, _ = env.step(action)
            s = env.transition
            bad |= active & (s["failed"] | u | (s["fallback"] != 0) | (s["rejected"] != 0))
            log.append(
                torch.stack(
                    (
                        s["identity"][:, 1],
                        s["obs"][:, 0],
                        s["next_obs"][:, 0],
                        s["reward"],
                        s["terminated"],
                        s["truncated"],
                        s["completed"],
                        s["success"],
                    ),
                    1,
                )
            )
            active &= ~(t | u)
            if step == 0:
                graph = env.m.graph
            assert env.m.graph is graph
            if step % 20 == 0 or step == 184:
                print(step, int(active.sum()), replay.size, int((bad | col.bad).sum()), flush=True)
                if not active.any():
                    break
        assert not (bad | col.bad | active).any()
        data = {k: v[: replay.size].cpu() for k, v in replay.data.items()}
        torch.save(
            dict(
                data=data,
                log=torch.stack(log).cpu(),
                goal=goal.cpu(),
                final={k: v.cpu() for k, v in final.items()},
                solves=env.solve_count,
            ),
            args.out / ("fine.pt" if args.refine else "cycles.pt"),
        )
        print("saved", replay.size, env.solve_count, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--refine", action="store_true")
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
