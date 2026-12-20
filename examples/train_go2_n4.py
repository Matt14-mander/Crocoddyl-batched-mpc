"""N4 single-episode comparison, scaling probes and online SAC."""

import argparse
import json
import tempfile
import time
from pathlib import Path

from isaaclab.app import AppLauncher


def run(args):
    import torch
    from go2_n1 import load_frozen
    from go2_n4_env import make_env
    from report_go2_tracking import summarize

    from crocoddyl_batched_mpc.horizontal import footholds
    from crocoddyl_batched_mpc.sac import SAC, Replay

    tmp = tempfile.TemporaryDirectory()
    load_frozen(tmp.name)
    train = args.mode == "train"
    evaluate = args.mode in ("rule", "random", "trained")
    n = 3 if evaluate else args.count
    env = make_env(args.device, n, evaluate)
    env.guard = not args.unrestricted
    try:
        env.reset(seed=37)
        env.episode.zero_()
        torch.manual_seed(37)
        agent = SAC(args.device, obs=65, actions=10)
        if args.mode == "trained":
            agent.restore(torch.load(args.checkpoint, weights_only=True))
        rng = torch.Generator(device=args.device).manual_seed(37)
        rows = env.rows
        active = rows >= 0
        steps = 240 if evaluate else args.steps
        replay = Replay(args.device, n * steps)
        logs = []
        data = {}
        summaries = []
        losses = []
        prev = None
        start = time.perf_counter()
        for k in range(steps):
            if not evaluate and not train and k == 5:
                state = [
                    env.episode,
                    env.prev,
                    env.m.warm,
                    env.last_mask,
                    env.previous_stride,
                    *env.c.buffers.values(),
                ]
                others = [x[1:].clone() for x in state]
                env._reset_idx(rows[:1])
                assert all(torch.equal(x[1:], old) for x, old in zip(state, others))
                assert not env.m.warm[0].any() and not env.c.requests[0] and not env.prev[0].any()
            if k == 6:
                torch.cuda.synchronize()
                warm = time.perf_counter()
            obs = env._obs()
            with torch.no_grad():
                if args.mode == "rule":
                    a = torch.zeros_like(env.prev)
                    a[:, 6:] = a.new_tensor([-0.3, 0.9, -0.9, 0.3])
                elif args.mode == "trained" or (train and k >= 8):
                    a = agent.policy(obs, not train)[0]
                else:
                    a = torch.rand(n, 10, device=args.device, generator=rng) * 2 - 1
            ep = env.episode.clone()
            _, reward, term, trunc, _ = env.step(a)
            s = env.transition
            ids = s["identity"]
            assert torch.equal(ids[:, 0], rows) and torch.equal(ids[:, 1], ep)
            assert torch.equal(a, s["action"]) and torch.equal(reward, s["reward"])
            assert torch.equal(term, s["terminated"]) and torch.equal(trunc, s["truncated"])
            assert torch.equal(s["bootstrap"], ~term)
            assert all(v.isfinite().all() for v in s.values())
            torch.testing.assert_close(obs, s["obs"])
            if prev is not None:
                same = ep == prev["identity"][:, 1]
                torch.testing.assert_close(obs[same], prev["next_obs"][same])
            prev = s
            pick = s["selected"]
            expected = footholds(obs[:, :2], env.target, env.previous_stride, a, guard=env.guard)[2]
            assert torch.equal(s["order"][pick], expected[pick])
            replay.add(s)
            if train and k >= 8 and replay.size >= 256:
                losses.append(agent.update(replay.sample()))
            summaries.append(
                torch.stack(
                    (
                        s["failed"],
                        s["drift"],
                        pick,
                        s["completed"],
                        s["velocity"][:, 0],
                        s["next_obs"][:, 0],
                        s["fallback"],
                        s["reward"],
                    ),
                    1,
                )
            )
            if evaluate:
                logs.append(
                    torch.stack(
                        (
                            active,
                            s["velocity"][:, 0],
                            s["desired"][:, 0],
                            reward,
                            s["next_obs"][:, 0],
                            s["next_obs"][:, 1],
                        ),
                        1,
                    )
                )
                end = active & (term | trunc)
                for key, field in dict(
                    final="next_obs",
                    count="completed",
                    stable="stable",
                    span="span",
                    events="events",
                    failed="failed",
                    timeout="truncated",
                    limit="limit",
                    fallback="fallback",
                    rejected="rejected",
                ).items():
                    v = s[field]
                    data.setdefault(key, torch.zeros_like(v))[end] = v[end]
                for key, v in dict(
                    stopped=s["next_obs"][:, 62].bool(), drift=s["drift"][:, None], episode=ep
                ).items():
                    data.setdefault(key, torch.zeros_like(v))[end] = v[end]
                active &= ~(term | trunc)
            if k % 10 == 0 or not active.any():
                print(
                    "progress",
                    k + 1,
                    s["next_obs"][:3, 0].tolist(),
                    int(s["failed"].sum()),
                    float(s["drift"].max()),
                    agent.updates,
                    round(time.perf_counter() - start, 2),
                    flush=True,
                )
            if not active.any():
                break
        torch.cuda.synchronize()
        wall = time.perf_counter() - start
        stats = torch.stack(summaries).cpu()
        routes = torch.stack([r for r, _ in env.m.history]).cpu()
        ms = torch.tensor([t for _, t in env.m.history])
        result = dict(
            mode=args.mode,
            guard=env.guard,
            n=n,
            steps=k + 1,
            wall_s=wall,
            transitions=replay.size,
            routes=torch.bincount(routes.flatten(), minlength=5).tolist(),
            median_ms=float(ms[1:].median()),
            p95_ms=float(ms[1:].quantile(0.95)),
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            failures=int(stats[:, :, 0].sum()),
            drift_mm=float(stats[:, :, 1].max() * 1000),
            decisions=int(stats[:, :, 2].sum()),
            landings=int(stats[:, :, 3].amax(0).sum()),
            mean_dx=float(stats[-1, :, 5].mean()),
            updates=agent.updates,
        )
        if evaluate:
            data.update(
                log=torch.stack(logs),
                ticks=torch.stack(env.traces),
                active=active,
                target=env.target,
                rapid=torch.tensor(True),
                flow=torch.tensor(True),
            )
            raw = {k: v.cpu() for k, v in data.items()}
            torch.save(raw, args.out.with_suffix(".trace.pt"))
            result["runs"] = summarize(raw)["runs"]
            result["passed"] = all(r["rapid_passed"] for r in result["runs"])
        else:
            result["transitions_s"] = (steps - 6) * n / (start + wall - warm)
            result["passed"] = bool(
                not result["failures"]
                and not result["routes"][4]
                and result["drift_mm"] <= 10
                and result["landings"]
            )
        if train:
            metrics = torch.stack(losses)
            assert metrics.isfinite().all()
            assert all(p.isfinite().all() for p in agent.parameters())
            for key, v in replay.data.items():
                assert v.isfinite().all()
            identity = replay.data["identity"].view(steps, n, 3)
            assert (identity[:, :, 0] == rows).all()
            assert identity.flatten(0, 1).unique(dim=0).shape[0] == n * steps
            same = identity[1:, :, 1] == identity[:-1, :, 1]
            torch.testing.assert_close(
                replay.data["obs"].view(steps, n, -1)[1:][same],
                replay.data["next_obs"].view(steps, n, -1)[:-1][same],
            )
            result.update(
                episodes=int(replay.data["terminated"].sum()),
                timeouts=int(replay.data["truncated"].sum()),
            )
            result.update(first=metrics[0].tolist(), last=metrics[-1].tolist())
            torch.save(agent.checkpoint(), args.out.with_suffix(".pt"))
            torch.save(replay.state_dict(), args.out.with_suffix(".replay.pt"))
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print("RESULT", args.mode, result["passed"], result["routes"], flush=True)
    finally:
        env.close()
        tmp.cleanup()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["rule", "random", "trained", "probe", "train"], required=True)
    p.add_argument("--unrestricted", action="store_true")
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--count", type=int, default=8)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--checkpoint", type=Path)
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    if args.mode == "trained" and args.checkpoint is None:
        p.error("trained evaluation requires --checkpoint")
    if (
        args.steps <= 8
        or args.count < 1
        or (args.mode == "train" and args.count * args.steps < 256)
    ):
        p.error("insufficient steps or batch")
    app = AppLauncher(args)
    try:
        run(args)
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.app.close()
