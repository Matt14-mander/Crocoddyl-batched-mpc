"""Collect real PhysX transitions with one solver fault and one time limit."""

import argparse
import json
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher


def run(args):
    import torch
    from audit_go2_sac import audit
    from go2_sac_env import Go2AugMPCEnvCfg, Go2SACEnv

    class Trial(Go2SACEnv):
        step_id = -1
        checks = 0

        def _solve(self, x, r, a, masks, points):
            if self.step_id == 8 and self.solve_count == 100:
                points[0, 1, :, 0] += 0.1
            return super()._solve(x, r, a, masks, points)

        def _get_dones(self):
            if self.step_id == 16:
                self.episode_length_buf[1] = self.max_episode_length
            return super()._get_dones()

        def _reset_idx(self, ids):
            if self.step_id < 0:
                return super()._reset_idx(ids)

            def cache():
                return [
                    *self.c.buffers.values(),
                    self.last_mask,
                    self.prev,
                    self.command,
                    self.m.warm,
                    self.m.forces,
                    self._pending_joint_efforts,
                    self.goal,
                    self.episode,
                ]

            keep = torch.ones_like(self.rows, dtype=torch.bool)
            keep[ids] = False
            old = [x[keep].clone() for x in cache()]
            if self.step_id == 8:
                assert self.fallback[0] > 0 and self._pending_joint_efforts[0].isfinite().all()
                assert self._pending_joint_efforts[0].abs().max() > 0
            super()._reset_idx(ids)
            assert all(torch.equal(x[keep], y) for x, y in zip(cache(), old))
            assert self.last_mask[ids].all() and not self.c.requests[ids].any()
            assert not self.m.warm[ids].any() and not self.m.forces[ids].any()
            assert not self.prev[ids].any() and not self._pending_joint_efforts[ids].any()
            self.checks += 1

    cfg = Go2AugMPCEnvCfg()
    cfg.scene.num_envs = 128
    cfg.sim.device = args.device
    cfg.action_space = 3
    cfg.observation_space = 56
    cfg.episode_length_s = 36.0
    cfg.seed = 37
    env = Trial(cfg)
    try:
        obs, _ = env.reset(seed=37)
        samples = []
        rng = torch.Generator(device=env.device).manual_seed(37)
        for i in range(120):
            env.step_id = i
            action = torch.rand(128, 3, device=env.device, generator=rng) * 2 - 1
            if i == 0:
                action[0, 2] = 1.0
            before = obs["policy"].clone()
            obs, reward, term, trunc, _ = env.step(action)
            s = env.transition
            if i < 8 and (term | trunc).any():
                raise RuntimeError(f"unexpected startup termination at step {i}")
            for x, y in (
                (before, s["obs"]),
                (action, s["action"]),
                (reward, s["reward"]),
                (term, s["terminated"]),
                (trunc, s["truncated"]),
            ):
                torch.testing.assert_close(x, y, rtol=0, atol=0)
            s["returned"] = obs["policy"].clone()
            samples.append(s)
            if i % 10 == 0 or term.any() or trunc.any():
                print(
                    i,
                    int(term.sum()),
                    int(trunc.sum()),
                    int(s["completed"].sum()),
                    int(s["rejected"].count_nonzero()),
                    flush=True,
                )
        data = {k: torch.stack([s[k] for s in samples]).cpu() for k in samples[0]}
        args.out.mkdir(parents=True, exist_ok=True)
        torch.save(data, args.out / "transitions.pt")
        report = audit(data)
        report.update(reset_checks=env.checks, mpc_ticks=env.solve_count)
        print("PASS", report, flush=True)
        (args.out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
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
