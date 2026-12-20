"""Guarded free-contact N3 probes and online SAC."""

import argparse
import json
import tempfile
from pathlib import Path

from isaaclab.app import AppLauncher


def run(args):
    import torch
    from check_go2_free import run as probe
    from go2_backend import ROUTES, Backend
    from go2_n1 import load_frozen
    from go2_n3_backend import BASELINE, FastHybrid, SparseHybrid

    from crocoddyl_batched_mpc.free_contact import FreeContact

    def setup(env):
        nonlocal backend
        tracker = env.tracking.controller.mpc
        if args.full:
            backend = Backend(tracker, 5, "hybrid")
        else:
            backend = SparseHybrid(tracker) if args.sparse else FastHybrid(tracker)
        env.m = backend
        env.c = FreeContact(backend.model, args.count, env.cfg.foot_contact_force_threshold, 5)
        torch.cuda.reset_peak_memory_stats()

    backend = None
    with tempfile.TemporaryDirectory() as tmp:
        load_frozen(tmp)
        result = train(args, setup) if args.train else probe(args, setup)
        r = torch.stack([t for t, _ in backend.history]).cpu()
        ms = torch.tensor([t for _, t in backend.history])
        result.update(
            baseline=BASELINE,
            full=args.full,
            first_ms=float(ms[0]),
            median_ms=float(ms[1:].median()),
            p95_ms=float(ms[1:].quantile(0.95)),
            peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
            routes=dict(zip(ROUTES, torch.bincount(r.flatten(), minlength=5).tolist())),
            retry_rows=getattr(backend, "work", None),
        )
        assert result["routes"]["reject"] == result["fallback"]
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print("RESULT", result, flush=True)


def train(args, setup):
    import time

    import torch
    from go2_free_env import make_free_env

    from crocoddyl_batched_mpc.sac import SAC, Replay

    n = args.count
    device = args.device
    env = make_free_env(device, n)
    try:
        setup(env)
        env.reset(seed=37)
        torch.manual_seed(37)
        agent = SAC(device, obs=67, actions=10)
        initial = torch.nn.utils.parameters_to_vector(agent.actor.parameters()).detach().clone()
        replay = Replay(device, n * args.steps)
        rng = torch.Generator(device=device).manual_seed(37)
        losses = []
        stats = []
        rows = env.rows
        owner = torch.full((n, 3), -1, device=device, dtype=torch.long)
        leg = torch.zeros((n, 4), device=device, dtype=torch.bool)
        previous = None
        clean = 0
        torch.cuda.synchronize()
        start = time.perf_counter()
        for step in range(args.steps):
            x = env._obs()
            old = env.episode.clone()
            with torch.no_grad():
                a = (
                    torch.rand((n, 10), device=device, generator=rng) * 2 - 1
                    if step < 16
                    else agent.policy(x)[0]
                )
            _, reward, term, trunc, _ = env.step(a)
            s = env.transition
            ids = s["identity"]
            assert torch.equal(ids[:, 0], rows) and torch.equal(ids[:, 1], old)
            assert torch.equal(a, s["action"]) and torch.equal(reward, s["reward"])
            assert torch.equal(term, s["terminated"]) and torch.equal(trunc, s["truncated"])
            assert torch.equal(s["bootstrap"], ~term)
            torch.testing.assert_close(x, s["obs"])
            torch.testing.assert_close(s["terms"].sum(1) - 3 * s["failed"].float(), reward)
            torch.testing.assert_close(s["target"] - x[:, :2], x[:, -4:-2])
            torch.testing.assert_close(s["command"][:, :6], (a[:, :6] * env.c.bounds).float())
            if previous is not None:
                same = ~(previous["terminated"] | previous["truncated"])
                assert torch.equal(old, previous["identity"][:, 1] + (~same).long())
                assert (ids[same, 2] == previous["identity"][same, 2] + 1).all()
                torch.testing.assert_close(x[same], previous["next_obs"][same])
            accept = s["accepted"]
            expected = (
                (a[:, 6:] < 0)
                & (env.c.legs == a[:, 6:].argmin(1, keepdim=True))
                & s["eligible"][:, None]
            )
            assert torch.equal(accept, expected) and torch.equal(accept, s["command"][:, 6:] < 0)
            new = accept.any(1, keepdim=True)
            owner = torch.where(new, ids, owner)
            leg = torch.where(new, accept, leg)
            ev = s["events"]
            active = ev.any(1).any(1)
            assert torch.equal(s["owner"][active], owner[active])
            assert (owner[active, 1] == old[active]).all() and not (ev.any(1) & ~leg).any()
            previous = s
            valid = ~s["failed"] & (s["bad_ticks"] == 0)
            assert all(t.isfinite().all() for t in s.values())
            if valid.any():
                batch = {k: s[k][valid] for k in replay.keys}
                replay.add(batch)
                for k, v in batch.items():
                    assert torch.equal(replay.data[k][clean : replay.size], v)
                clean = replay.size
            stats.append(
                dict(
                    accepted=accept.sum(0),
                    events=ev.sum(0),
                    fail=s["failed"].sum(),
                    fallback=s["bad_ticks"].sum(),
                    drift=s["drift"].max(),
                    reward=reward.mean(),
                    timeout=trunc.sum(),
                    motion=s["velocity"].norm(dim=1).mean(),
                    success=s["success"].sum(),
                )
            )
            if step >= 16 and clean >= 256:
                losses.append(agent.update(replay.sample(256)))
            if step % 10 == 0 or step + 1 == args.steps:
                print(
                    "online",
                    step + 1,
                    clean,
                    agent.updates,
                    int(stats[-1]["fail"]),
                    round(time.perf_counter() - start, 2),
                    flush=True,
                )
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        summary = {k: torch.stack([v[k] for v in stats]).cpu() for k in stats[0]}
        metrics = torch.stack(losses).cpu()
        assert metrics.isfinite().all()
        delta = float(
            (
                torch.nn.utils.parameters_to_vector(agent.actor.parameters()).detach() - initial
            ).norm()
        )
        assert delta > 0 and all(t.isfinite().all() for t in agent.parameters())
        peak = torch.cuda.max_memory_allocated() / 2**20
        torch.save(
            dict(agent=agent.checkpoint(), metrics=metrics, summary=summary),
            args.out.with_suffix(".pt"),
        )
        restored = SAC(device, obs=67, actions=10)
        restored.restore(torch.load(args.out.with_suffix(".pt"), weights_only=True)["agent"])
        with torch.no_grad():
            assert torch.equal(agent.policy(x, True)[0], restored.policy(x, True)[0])
        torch.save(replay.state_dict(), args.out.with_suffix(".replay.pt"))
        return dict(
            rows=n,
            steps=args.steps,
            transitions=n * args.steps,
            replay_rows=clean,
            updates=agent.updates,
            actor_delta=delta,
            first_update=metrics[0].tolist(),
            last_update=metrics[-1].tolist(),
            checkpoint_checked=True,
            seconds=seconds,
            transitions_s=clean / seconds,
            peak_mib=peak,
            accepted=summary["accepted"].sum(0).tolist(),
            events=summary["events"].sum(0).tolist(),
            failed=int(summary["fail"].sum()),
            fallback=int(summary["fallback"].sum()),
            max_drift_mm=float(summary["drift"].max() * 1000),
            timeouts=int(summary["timeout"].sum()),
            success=int(summary["success"].sum()),
            reward_mean=float(summary["reward"].mean()),
            mean_speed_mps=float(summary["motion"].mean()),
            mpc_batches=env.solve_count,
            passed=bool(
                clean >= 100000
                and clean == n * args.steps
                and not summary["timeout"].any()
                and summary["drift"].max() <= 0.01
                and summary["events"][:, 2].sum() > 0
            ),
        )
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--out", type=Path, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--full", action="store_true")
    mode.add_argument("--sparse", action="store_true", help="experimental compact retries")
    p.add_argument("--train", action="store_true")
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    app = AppLauncher(args)
    try:
        run(args)
    finally:
        app.app.close()
