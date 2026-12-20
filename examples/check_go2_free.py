"""B2 seeded, bounded ten-channel PhysX probes."""

import argparse
import json
import time
from pathlib import Path

from isaaclab.app import AppLauncher


def run(args, setup=None):
    import torch
    from go2_free_env import make_free_env

    from crocoddyl_batched_mpc.sac import Replay

    n = args.count
    replay = Replay(args.device, n * args.steps)
    env = make_free_env(args.device, n)
    try:
        if setup:
            setup(env)
        env.reset(seed=37)
        rows = env.rows
        c = env.c
        log = []
        rng = torch.Generator(device=args.device).manual_seed(37)

        for step in range(args.steps):
            if step == 5:
                state = [
                    env.episode,
                    env.target,
                    env.m.warm,
                    env.prev,
                    env.last_mask,
                    *c.buffers.values(),
                ]
                other = [t[1:].clone() for t in state]
                ep = env.episode[0].clone()
                assert c.busy[0]
                env._reset_idx(rows[:1])
                assert all(torch.equal(t[1:], old) for t, old in zip(state, other))
                assert (
                    env.episode[0] == ep + 1
                    and not c.busy[0]
                    and not env.m.warm[0].any()
                    and not env.prev[0].any()
                )
            if step == 6:
                torch.cuda.synchronize()
                start = time.perf_counter()
                first = env.solve_count
            a = torch.rand((n, 10), device=args.device, generator=rng) * 2 - 1
            if step == 2:
                a[0, 6] = -1
            old = env.episode.clone()
            _, reward, term, trunc, _ = env.step(a)
            if step == 0:
                graph = env.m.local.graph if setup else env.m.graph
            assert graph is (env.m.local.graph if setup else env.m.graph) and graph is not None
            s = env.transition
            replay.add(s)
            log.append((a, old, reward.clone(), term.clone(), trunc.clone(), s))

            if step % 10 == 0:
                print(
                    step,
                    int(s["failed"].sum()),
                    int(s["bad_ticks"].sum()),
                    float(s["drift"].max()),
                    flush=True,
                )
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        a, episodes, rewards, term, trunc = [torch.stack(v) for v in list(zip(*log))[:5]]
        s = {k: torch.stack([item[-1][k] for item in log]) for k in log[0][-1]}
        assert all(v.isfinite().all() for v in s.values())
        assert torch.equal(a, s["action"]) and torch.equal(rewards, s["reward"])
        assert (
            torch.equal(s["terminated"], term)
            and torch.equal(trunc, s["truncated"])
            and torch.equal(s["bootstrap"], ~term)
        )
        torch.testing.assert_close(s["target"] - s["obs"][..., :2], s["obs"][..., -4:-2])
        torch.testing.assert_close(
            s["next_obs"][..., :2] - s["obs"][..., :2], s["velocity"] * env.step_dt
        )
        torch.testing.assert_close(s["terms"].sum(-1) - 3 * s["failed"].float(), rewards)
        torch.testing.assert_close(s["command"][..., :6], (a[..., :6] * c.bounds).float())
        for key in replay.keys:
            assert torch.equal(s[key].flatten(0, 1), replay.data[key])
        ids = s["identity"]
        same = episodes[1:] == episodes[:-1]
        assert (ids[1:, :, 2][same] == ids[:-1, :, 2][same] + 1).all()
        torch.testing.assert_close(s["obs"][1:][same], s["next_obs"][:-1][same])
        assert not s["events"][5, 0].any()
        assert not s["accepted"][5, 0].any()
        assert not s["obs"][5, 0, 44:54].any()
        assert (ids[..., 0] == rows).all() and torch.equal(ids[..., 1], episodes)
        requests = a[..., 6:] < 0
        accept = s["accepted"]
        expected = (
            requests & (c.legs == a[..., 6:].argmin(-1, keepdim=True)) & s["eligible"][..., None]
        )
        assert torch.equal(accept, expected)
        assert torch.equal(accept, s["command"][..., 6:] < 0)
        events = s["events"]
        owner = torch.zeros_like(rows)
        for j in range(args.steps):
            owner = torch.where(accept[j].any(1), j, owner)
            active = events[j].any(1).any(1)
            assert (s["owner"][j, active] == ids[owner[active], rows[active]]).all()
            assert (episodes[j, active] == episodes[owner[active], rows[active]]).all()
            assert not (events[j].any(1) & ~accept[owner, rows]).any()
        lift = events[:, :, 0].sum((0, 1))
        recovered = events[:, :, 2].sum((0, 1))
        bad = int(s["bad_ticks"].sum())
        result = dict(
            replay_rows=replay.size,
            rows=n,
            steps=args.steps,
            transitions=n * args.steps,
            mpc_batches=env.solve_count,
            requests=int(requests.sum()),
            blocked=int((requests & ~s["eligible"][..., None]).sum()),
            conflict=int((requests & ~accept & s["eligible"][..., None]).sum()),
            accepted=accept.sum((0, 1)).tolist(),
            swing=lift.tolist(),
            recovered=recovered.tolist(),
            tripod_ticks=events[:, :, 1].sum((0, 1)).tolist(),
            failed=int(term.sum()),
            fallback=bad,
            usable_fraction=1 - bad / (n * env.solve_count),
            max_drift_mm=float(s["drift"].max() * 1000),
            max_lift_mm=float(s["peak"].max() * 1000),
            effective_swings_s=float(events[6:, :, 0].sum()) / seconds,
            seconds=seconds,
            transitions_s=n * (args.steps - 6) / seconds,
            mpc_rows_s=(env.solve_count - first) * n / seconds,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            passed=bool(
                not term.any()
                and not trunc.any()
                and not bad
                and recovered.sum() > 0
                and s["drift"].max() <= 0.01
            ),
        )
        if setup:
            return result
        print(result, flush=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--out", type=Path, required=True)
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    app = AppLauncher(args)
    try:
        run(args)
    finally:
        app.app.close()
