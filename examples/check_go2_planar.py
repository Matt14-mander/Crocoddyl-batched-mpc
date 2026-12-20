"""B1 independent target, termination and replay semantics smoke test."""

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher


def run(args):
    import torch
    from go2_planar_env import make_planar_env

    env = make_planar_env(args.device, seconds=6.0)
    try:
        env.reset(seed=37)
        target = env.target.clone()
        delta = target - env._state()[:, :2]
        assert (
            (delta.norm(dim=1) <= 5).all()
            and (delta.min(0).values < 0).all()
            and (delta.max(0).values > 0).all()
        )
        action = torch.zeros_like(env.prev)
        action[:, 0] = -0.5
        action[:, 2] = 1
        timeouts = failures = 0
        drift = 0.0
        changes = 0
        for step in range(27):
            if step == 6:
                env.target[2] = env._state()[2, :2].float() + action.new_tensor([0.0, -0.25])
                changes += 1
            if step == 10:
                before = env.target.clone()
                episode = env.episode.clone()
                warm = env.m.warm.clone()
                env._reset_idx(env.rows[:1])
                assert torch.equal(before[1:], env.target[1:]) and not torch.equal(
                    before[0], env.target[0]
                )
                assert torch.equal(warm[1:], env.m.warm[1:]) and not env.m.warm[0].any()
                assert torch.equal(env.episode, episode + (env.rows == 0).long())
                assert not env.c.requests[0] and not env.prev[0].any()
            if step == 15:
                env.c.failed[1] = True
            goal = env.target.clone()
            _, reward, term, trunc, _ = env.step(action)
            s = env.transition
            if step == 0:
                graph = env.m.graph
            assert graph is env.m.graph and graph is not None
            assert all(v.isfinite().all() for v in s.values())
            torch.testing.assert_close(goal, s["target"])
            torch.testing.assert_close(goal - s["obs"][:, :2], s["obs"][:, -4:-2])
            torch.testing.assert_close(goal - s["next_obs"][:, :2], s["next_obs"][:, -4:-2])
            torch.testing.assert_close(s["desired"], s["obs"][:, -2:])
            torch.testing.assert_close(s["terms"].sum(1) - 3 * s["failed"].float(), reward)
            assert torch.equal(s["bootstrap"], ~term) and not (term & trunc).any()
            assert torch.equal(term, (env.rows == 1) & (step == 15))
            assert not s["fallback"].any() and not s["rejected"].any()
            assert (s["desired"].norm(dim=1) <= 1.000001).all()
            if step == 6:
                torch.testing.assert_close(
                    s["desired"][2], action.new_tensor([0.0, -0.25]), atol=1e-5, rtol=0
                )
            drift = max(drift, float(s["drift"].max()))
            timeouts += int(trunc.sum())
            failures += int(term.sum())
        assert timeouts == 6 and failures == 1 and drift <= 0.01
        result = dict(
            seed=37,
            rows=8,
            transitions=216,
            initial_goals_m=target.tolist(),
            manual_reset=1,
            target_changes=changes,
            injected_failures=failures,
            truncations=timeouts,
            mpc_batches=env.solve_count,
            max_stance_mm=drift * 1000,
            passed=True,
        )
        args.out.write_text(json.dumps(result, indent=2) + "\n")
        print(result, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    app = AppLauncher(args)
    try:
        run(args)
    finally:
        app.app.close()
