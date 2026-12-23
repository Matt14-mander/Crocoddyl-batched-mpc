"""N8 online SAC with independent per-foot injection and the N4 hybrid backend."""

import argparse
import json
import tempfile
import time
from pathlib import Path

from isaaclab.app import AppLauncher


def run(args):
    import torch
    from go2_n4_env import HorizontalHybrid
    from go2_sac_env import Go2AugMPCEnvCfg, Go2SACEnv

    from crocoddyl_batched_mpc.goal_tracking import sample_goals, velocity_command
    from crocoddyl_batched_mpc.rolling_contact import (
        FreeRollingContact,
        PlannedContact,
        RollingContact,
    )
    from crocoddyl_batched_mpc.sac import SAC, Replay

    class Env(Go2SACEnv):
        def _solve_mpc_control_step(self):
            # Keep the graph batch fixed but quarantine earlier failures until Isaac resets.
            self.skip = self.c.failed.clone()
            old = self._pending_joint_efforts.clone()
            super()._solve_mpc_control_step()
            self._pending_joint_efforts.copy_(
                torch.where(self.skip[:, None], old, self._pending_joint_efforts)
            )
            route = self.m.history[-1][0]
            route.masked_fill_(self.skip, -1)
            if self.c.free:
                self.c.recover(route, self.before_solve, self._pending_joint_efforts)
                if args.probe:
                    probe.tick(self, route)

        def _solve(self, x, r, a, m, p):
            if self.c.free:
                self.before_solve = self.c.failed.clone()
                self.c.previous_ok &= (self.previous_support == m[:, 0]).all(1)
                self.c.previous_ok &= (self._loads() > self.c.threshold).eq(m[:, 0]).all(1)
                self.previous_support.copy_(m[:, 0])
            skip = self.skip
            stand = self.m.model.standing_state
            self.m.reset(skip)
            return self.m.compute(
                torch.where(skip[:, None], stand, x),
                torch.where(skip[:, None, None], stand, r),
                a.masked_fill(skip[:, None, None], 0),
                m | skip[:, None, None],
                torch.where(skip[:, None, None, None], self.m.model.contact_positions, p),
            )

        def _reset_idx(self, ids):
            super()._reset_idx(ids)
            if hasattr(self, "targets"):
                self.targets[ids] = sample_goals(torch.zeros_like(self.targets[ids]), args.radius)
                self._pending_joint_efforts[ids] = 0

        def _obs(self):
            c = self.c
            x = self._state().float()
            return torch.cat(
                [
                    x,
                    self.prev,
                    self.targets - x[:, :2],
                    velocity_command(x[:, :2], self.targets, args.speed, 1.0),
                    self._loads() / 150,
                    # Frozen N10 policies must see the original eligibility feature.
                    c.eligible & (c.stance > 0)
                    if args.probe == "trace" and args.planned
                    else c.eligible,
                    c.remaining / c.flight,
                    c.stance.clamp_max(50) / 50,
                    c.plan().flatten(1),
                    c.filtered.float(),
                    self.rejected[:, None].float(),
                ],
                1,
            ).float()

        def _pre_physics_step(self, a):
            self.before = self._obs()
            self.identity = torch.stack(
                (self.rows, self.episode, self.episode_length_buf.long()), 1
            )
            self.prev.copy_(a)
            command = a.clone()
            command[:, :6] *= args.scale
            self.c.submit(command, self.identity)
            self.command.copy_(command)
            if args.probe:
                probe.decision(self)

        def _get_rewards(self):
            c = self.c
            d0 = self.before[:, 47:49].norm(dim=1)
            d1 = self.final[:, 47:49].norm(dim=1)
            vel = (self.final[:, :2] - self.before[:, :2]) / self.step_dt
            err = (vel - self.before[:, 49:51]).norm(dim=1)
            progress = d0 - d1
            arrived = (d1 < 0.04) & (vel.norm(dim=1) < 0.03) & ~c.active.any(1) & ~self.done
            reward = (
                8 * progress
                + 0.5 * torch.exp(-err / 0.12)
                - 0.02 * self.prev.square().mean(1)
                + arrived.float()
                - 3 * self.done.float()
            )
            if c.free:
                reward -= c.penalty()
            self.transition = dict(
                obs=self.before,
                action=self.prev.clone(),
                reward=reward.clone(),
                next_obs=self.final,
                terminated=self.done.clone(),
                truncated=self.timeout.clone(),
                identity=self.identity,
                command=self.command.clone(),
                owner=c.owner.clone(),
                accepted=c.accepted.clone(),
                start=c.start.clone(),
                request_tick=c.requested_at.clone(),
                target=c.target.clone(),
                launch=c.launched.clone(),
                lift=c.lifted.clone(),
                land=c.landed.clone(),
                progress=progress,
                arrived=arrived,
                speed=vel.norm(dim=1),
                velocity_error=err,
                drift=c.drift.amax(1),
                error=c.error.amax(1),
                peak=c.peak.clone(),
                rejected=self.fallback.clone(),
            )
            if c.free:
                for key in ("busy", "unloaded", "unreachable", "capacity_block", "bridged"):
                    self.transition[key] = getattr(c, key).clone()
                self.transition["contact_cost"] = c.penalty()
            return reward

    cfg = Go2AugMPCEnvCfg()
    cfg.scene.num_envs = n = args.count
    cfg.sim.device = args.device
    cfg.seed = args.seed
    cfg.action_space = 10
    cfg.observation_space = 234
    cfg.episode_length_s = args.seconds
    env = Env(cfg, horizon=5)
    try:
        env.m = HorizontalHybrid(env.tracking.controller.mpc)
        scheduler = FreeRollingContact if args.free_contact else RollingContact
        if args.planned:
            scheduler = PlannedContact
        env.c = scheduler(env.m.model, n, cfg.foot_contact_force_threshold)
        env.previous_support = torch.ones_like(env.last_mask)
        env.prev = torch.zeros_like(env.command)
        env.targets = torch.zeros(n, 2, device=args.device)
        env.reset(seed=args.seed)
        torch.manual_seed(args.seed)
        agent = SAC(args.device, obs=234, actions=10, seed=args.seed + 2)
        replay = Replay(args.device, args.capacity, args.seed + 1)
        replay.keys = (
            *Replay.keys,
            "owner",
            "accepted",
            "launch",
            "lift",
            "land",
            "command",
            "start",
            "request_tick",
            "target",
        )
        previous = None
        if args.probe:
            from go2_n11 import Probe

            probe = Probe(args, env)
        if args.resume:
            saved = torch.load(args.resume, weights_only=True, map_location="cpu")
            if saved.get("config", {}).get("free_contact", False) != args.free_contact:
                raise ValueError("Cannot reuse a different contact protocol")
            if args.mode == "train" and saved["config"].get("planned", False) != args.planned:
                raise ValueError("Start a fresh replay when changing injection semantics")
            if args.mode == "train" and "config" in saved:
                keys = ("count", "scale", "speed", "radius", "seconds", "capacity")
                if args.n9:
                    keys += ("batch", "updates", "warmup", "seed", "n9")
                for key in keys:
                    if vars(args)[key] != saved["config"][key]:
                        raise ValueError(f"Replay incompatible with changed {key}")
            agent.restore(saved["agent"])
            env.episode += int(saved["last_episode"]) + 1
            if args.mode == "train":
                replay.load_state_dict(saved["replay"])
                if args.n9:
                    previous = saved["monitor"]
                    torch.cuda.set_rng_state(saved["cuda_rng"], args.device)
                    torch.set_rng_state(saved["cpu_rng"])
                    env.targets.copy_(sample_goals(torch.zeros_like(env.targets), args.radius))
            del saved

        def save():
            temp = args.out.with_suffix(".tmp")
            torch.save(
                dict(
                    config={
                        k: v for k, v in vars(args).items() if isinstance(v, (int, float, str))
                    },
                    agent=agent.checkpoint(),
                    replay=replay.state_dict(cpu=True),
                    cuda_rng=torch.cuda.get_rng_state(args.device),
                    cpu_rng=torch.get_rng_state(),
                    last_episode=int(env.episode.max()),
                    monitor=monitor.state() if monitor else None,
                ),
                temp,
            )
            temp.replace(args.out.parent / "latest.pt" if args.n9 else args.out.with_suffix(".pt"))

        monitor = None
        if args.n9:
            from go2_n9_monitor import Monitor

            monitor = Monitor(args, env, agent, replay, previous)
            if not args.resume and args.mode == "train" and not args.probe:
                tmp = args.out.parent / "policy_0.tmp"
                torch.save(
                    dict(
                        agent=agent.checkpoint(),
                        config={"free_contact": args.free_contact},
                        last_episode=int(env.episode.max()),
                    ),
                    tmp,
                )
                tmp.replace(args.out.parent / "policy_0.pt")
        stats = torch.zeros(15, device=args.device, dtype=torch.float64)
        loss = None
        rows = env.rows
        total = 0
        start = time.perf_counter()
        begin = replay.total // n if args.n9 else 0
        for k in range(begin, args.steps):
            ep = env.episode.clone()
            with torch.no_grad():
                obs = env._obs()
                if args.probe == "motion":
                    a = probe.actions(k)
                elif args.mode == "rule":
                    a = torch.zeros_like(env.prev)
                    a[:, 6:] = 1
                    a[:, 0] = 0.3
                    if k % 4 == 2:
                        a[:, [6, 9] if k % 8 == 2 else [7, 8]] = -1
                elif args.mode == "random" or (args.mode == "train" and replay.total < args.warmup):
                    a = torch.rand_like(env.prev) * 2 - 1
                else:
                    a = agent.policy(obs, args.mode == "eval")[0]
                _, r, term, trunc, _ = env.step(a)
                s = env.transition
                assert torch.equal(s["identity"][:, 0], rows) and torch.equal(
                    s["identity"][:, 1], ep
                )
                assert (
                    torch.equal(obs, s["obs"])
                    and torch.equal(a, s["action"])
                    and torch.equal(r, s["reward"])
                )
                assert torch.equal(term, s["terminated"]) and torch.equal(trunc, s["truncated"])
                assert s["next_obs"].isfinite().all() and r.isfinite().all()
                involved = s["launch"] | s["lift"] | s["land"] | s["accepted"]
                owner = s["owner"]
                assert (
                    (
                        (owner[:, :, :2] == s["identity"][:, None, :2]).all(2)
                        & (owner[:, :, 2] <= s["identity"][:, None, 2])
                    )
                    | ~involved
                ).all()
                assert (env.episode == ep + (term | trunc).long()).all()
                assert not env.c.active[term | trunc].any()
                if args.mode == "train":
                    replay.add(s)
                routes = torch.stack([v[0] for v in env.m.history])
                if args.probe:
                    probe.observe(s, routes)
                    env.m.history.clear()
                    if not probe.live.any():
                        break
                    continue
                if monitor:
                    monitor.observe(s, routes, env.m.history)
                total += int((routes >= 0).sum())
                env.m.history.clear()
                stats.add_(
                    torch.stack(
                        [
                            r.mean(),
                            s["progress"].mean(),
                            s["velocity_error"].mean(),
                            (a[:, 6:] < 0).sum(),
                            s["accepted"].sum(),
                            s["launch"].sum(),
                            s["lift"].sum(),
                            s["land"].sum(),
                            term.sum(),
                            trunc.sum(),
                            (routes == 4).sum(),
                            (routes >= 2).sum(),
                            (s["drift"] > 0.01).sum(),
                            (s["error"] > 0.01).sum(),
                            (s["peak"] >= 0.01).sum(),
                        ]
                    )
                )
            if args.mode == "train" and replay.size >= max(args.warmup, args.batch):
                for _ in range(args.updates):
                    loss = agent.update(replay.sample(args.batch))
                    if not loss.isfinite().all():
                        raise FloatingPointError("nonfinite SAC loss")
            if monitor:
                monitor.record(k + 1, loss)
                if args.mode == "train" and (k + 1) % 50 == 0 and k + 1 < args.steps:
                    save()
            elif k < 12 or k % 10 == 0 or k + 1 == args.steps:
                print(k, stats.tolist(), flush=True)
            if not monitor and args.mode == "train" and (k + 1) % 100 == 0:
                save()
        elapsed = time.perf_counter() - start
        if args.probe:
            probe.finish()
            return
        if monitor:
            if args.mode == "train":
                save()
            monitor.finish()
            return
        if loss is not None:
            save()
        values = stats.tolist()
        metrics = dict(
            zip(
                (
                    "reward progress velocity_error requested accepted launched lifted landed "
                    "terminated truncated rejected retry_or_reject drift_fail_steps "
                    "error_fail_steps peak_samples"
                ).split(),
                values,
                strict=True,
            )
        )
        for key in ("reward", "progress", "velocity_error"):
            metrics[key] /= args.steps
        metrics.update(
            seed=args.seed,
            seconds=args.seconds,
            radius=args.radius,
            speed=args.speed,
            mode=args.mode,
            scale=args.scale,
            steps=args.steps,
            count=n,
            transitions=n * args.steps,
            updates=agent.updates,
            solves=total,
            usable=1 - metrics["rejected"] / total,
            transitions_s=n * args.steps / elapsed,
            peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
        )
        print(metrics, flush=True)
        args.out.write_text(json.dumps(metrics, indent=2, allow_nan=False))
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--free_contact", action="store_true")
    p.add_argument("--planned", action="store_true")
    p.add_argument("--probe", choices=["motion", "trace"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n9", action="store_true", help="Cumulative step budget and N9 reports")
    p.add_argument("--count", type=int, default=128)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--mode", choices=["rule", "random", "train", "eval"], default="train")
    p.add_argument("--resume", type=Path)
    p.add_argument("--warmup", type=int, default=2048)
    p.add_argument("--capacity", type=int, default=150000)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--updates", type=int, default=4)
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--radius", type=float, default=1.0)
    p.add_argument("--speed", type=float, default=0.25)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=37)
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    if args.planned and not args.free_contact:
        p.error("--planned requires --free_contact")
    if args.probe and (
        args.n9
        or not args.free_contact
        or (args.probe == "motion" and (args.mode != "rule" or args.count != 5 or not args.planned))
        or (args.probe == "trace" and args.mode != "eval")
    ):
        p.error("Use the N11 probe commands")
    if (
        min(args.count, args.steps, args.batch, args.updates, args.speed, args.radius, args.seconds)
        <= 0
    ):
        p.error("Positive sizes, speeds and duration required")
    if args.capacity < max(args.batch, args.count, args.warmup) or args.warmup < 0:
        p.error("Invalid replay capacity or warmup")
    if args.out.suffix != ".json" or args.out.exists() or args.out.with_suffix(".pt").exists():
        p.error("Supply a fresh .json path")
    if not 0 < args.scale <= 1 or args.mode == "eval" and not args.resume:
        p.error("scale in (0,1] required, evaluation requires --resume")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    app = AppLauncher(args)
    try:
        from go2_n1 import load_frozen

        with tempfile.TemporaryDirectory() as folder:
            load_frozen(folder)
            run(args)
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.app.close()
