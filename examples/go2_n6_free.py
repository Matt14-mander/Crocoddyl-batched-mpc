"""PhysX protocol for independent injection, paired flight, rejection and held effort."""

import json

import torch
from go2_n4_env import Go2AugMPCEnvCfg, HorizontalEnv
from go2_sac_env import Go2SACEnv

from crocoddyl_batched_mpc.independent import Independent


class RequestEnv(HorizontalEnv):
    """Ten-channel request interface. Fault injection is confined to the test subclass."""

    def __init__(self, *args, recenter_after=20, **kw):
        super().__init__(*args, **kw)
        self.c = Independent(
            self.m.model,
            self.num_envs,
            self.cfg.foot_contact_force_threshold,
            recenter_after=recenter_after,
        )

    def _pre_physics_step(self, a):
        self.before = self._obs()
        self.identity = torch.stack((self.rows, self.episode, self.episode_length_buf.long()), 1)
        self.prev.copy_(a.clamp(-1, 1))
        self.selected = self.c.submit(self.prev, self.identity).any(1)

    def _solve_mpc_control_step(self):
        Go2SACEnv._solve_mpc_control_step(self)

    def _get_rewards(self):
        r = Go2SACEnv._get_rewards(self)
        self.transition.update(accepted=self.c.accepted.clone(), owner=self.c.owner.clone())
        return r


class FaultProbe(RequestEnv):
    def _solve_mpc_control_step(self):
        c = self.c
        old = self._pending_joint_efforts.clone()
        prev = c.completed.clone()
        anchors = c.anchors.clone()
        moving = c.moving.clone()
        i = c.index.clone()
        if self.motion is not None:
            self.motion.append((self._state().clone(), self._loads().clone()))
        Go2SACEnv._solve_mpc_control_step(self)
        route = self.m.history[-1][0]
        changed = (anchors != c.anchors).any(2)
        self.history.append(
            torch.stack(
                (
                    self.episode,
                    i,
                    c.completed,
                    self._state()[:, 0],
                    c.failed,
                    c.drift.amax(1),
                    c.error.amax(1),
                    route,
                    (self._pending_joint_efforts - old).abs().amax(1),
                    torch.where(moving, c.peak, torch.inf).amin(1).masked_fill(~moving.any(1), 0),
                    c.stable,
                    c.stop_ticks,
                    c.stop.amax(1) - c.stop.amin(1),
                    c.refused,
                    (changed & ~moving).any(1),
                    c.completed > prev,
                    (moving * self.bits).sum(1),
                    ((~self.last_mask) * self.bits).sum(1),
                    self._pending_joint_efforts.isfinite().all(1),
                    self._state()[:, 1],
                ),
                1,
            )
        )

    def _solve(self, x, r, a, m, p):
        if self.solve_count == 42:
            # A malformed support anchor in the fault row must never reach actuators.
            p = p.clone()
            p[-1, 1, 0, 0] += 0.02
        return self.m.compute(x, r, a, m, p)


def run(args):
    patterns = [
        [4, 1, 8, 2] * 2,
        [8, 2, 4, 1] * 2,
        [9, 6] * 4,
        [6, 9] * 4,
        [4, 1, 8, 2, 9, 6, 6, 9],
        [9, 6, 8, 2, 4, 1, 9, 6],
        [4, 1, 8, 2] * 2,
        [],
    ]
    n = len(patterns)
    cfg = Go2AugMPCEnvCfg()
    cfg.scene.num_envs = n
    cfg.sim.device = args.device
    cfg.action_space = 10
    cfg.observation_space = 65
    cfg.episode_length_s = 60.0
    cfg.seed = 37
    env = FaultProbe(
        cfg,
        [0.5] * n,
        record=False,
        horizon=5,
        profiles=[2] * n,
        rapid=True,
        flow=True,
        recenter_after=args.recenter_after,
    )
    try:
        c = env.c
        env.history = []
        env.motion = [] if args.record_motion else None
        env.bits = c.rows.new_tensor([1, 2, 4, 8])
        env.reset(seed=37)
        env.episode.zero_()
        seq = c.rows.new_tensor([v + [0] * (9 - len(v)) for v in patterns])
        waits = c.rows.new_tensor([0, 1, 0, 1, 2, 0, 1, 0])
        age = torch.zeros_like(c.rows)
        requests = []
        for k in range(88):
            age = torch.where(c.busy, 0, age + 1)
            codes = seq[c.rows, c.completed.clamp_max(8)]
            delay = waits * (1 + c.completed % 2)
            codes = torch.where((age > delay) & ~c.busy & (env.episode == 0) & (k >= 2), codes, 0)
            if k == 2:
                codes[6] = 3
            a = torch.zeros_like(env.prev)
            a[:, 6:] = torch.where((codes[:, None] & env.bits) != 0, -1.0, 1.0)
            _, _, term, trunc, _ = env.step(a)
            s = env.transition
            accepted = (s["accepted"] * env.bits).sum(1)
            assert ((accepted == 0) | (accepted == codes)).all()
            assert torch.equal(s["identity"][accepted > 0], s["owner"][accepted > 0])
            if k == 2:
                assert not accepted[6]
            if k == 3:
                assert (
                    term[-1]
                    and env.episode[-1] == 1
                    and not c.moving[-1].any()
                    and not env.m.warm[-1].any()
                )
            requests.append(torch.stack((codes, accepted, term, trunc), 1))
            if k % 10 == 0:
                print(k, c.completed.tolist(), env.episode.tolist(), flush=True)
        data = torch.stack(env.history).cpu()
        req = torch.stack(requests).cpu()
        torch.save(dict(data=data, requests=req), args.out.with_suffix(".pt"))
        if env.motion is not None:
            x, loads = zip(*env.motion, strict=True)
            torch.save(
                dict(x=torch.stack(x).cpu(), loads=torch.stack(loads).cpu(), data=data),
                args.out.with_suffix(".motion.pt"),
            )
        results = []
        assert data.isfinite().all() and not data[:, :, 14].any() and data[:, :, 18].all()
        for j, pattern in enumerate(patterns):
            v = data[data[:, j, 0] == 0, j]
            recovered = v[v[:, 15].bool()]
            order = recovered[:, 16].long().tolist()
            rejects = v[:, 7] == 4
            dx = float(v[-1, 3] - v[0, 3])
            dy = float(v[-1, 19] - v[0, 19])
            target = sum(x.bit_count() for x in pattern) * 0.005
            lift = (v[:, 1] == c.start).nonzero().flatten()
            intervals = {}
            for foot, bit in zip(("FL", "FR", "RL", "RR"), (1, 2, 4, 8), strict=True):
                times = lift[(v[lift, 16].long() & bit) != 0]
                intervals[foot] = (times.diff() * 0.02).tolist()
            assert torch.equal(v[lift, 16], v[lift, 17])
            result = dict(
                row=j,
                pattern=pattern,
                order=order,
                requests=req[:, j, 1].count_nonzero().item(),
                refused=int(v[-1, 13]),
                ticks=len(v),
                dx_m=dx,
                dy_m=dy,
                target_m=target,
                drift_mm=float(v[:, 5].max() * 1000),
                max_error_mm=float(v[:, 6].max() * 1000),
                peak_mm=(recovered[:, 9] * 1000).tolist(),
                recovery=recovered[:, 10].tolist(),
                lift_ticks=((v[:, 1] == c.start).nonzero().flatten()).tolist(),
                period_s=intervals,
                stable=int(v[-1, 11]),
                span_mm=float(v[-1, 12] * 1000),
                failed=bool(v[:, 4].any()),
                rejects=int(rejects.sum()),
                held=bool((v[rejects, 8] == 0).all()),
                routes=torch.bincount(v[:, 7].long(), minlength=5).tolist(),
            )
            result["passed"] = (
                bool(
                    order == pattern
                    and not result["failed"]
                    and result["stable"] >= 50
                    and result["span_mm"] <= 1
                    and (abs(dx - target) ** 2 + dy**2) ** 0.5 <= 0.004
                    and (recovered[:, 10] == 20).all()
                    and (recovered[:, 9] >= 0.01).all()
                )
                if pattern
                else bool(result["failed"] and rejects.any() and result["held"])
            )
            results.append(result)
            print(j, order, result["failed"], result["rejects"], dx, result["passed"])
        args.out.write_text(json.dumps(results, indent=2, allow_nan=False))
    finally:
        env.close()
