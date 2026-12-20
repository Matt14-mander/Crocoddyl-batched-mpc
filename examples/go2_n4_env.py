"""Ten-channel rolling horizontal crawl on the N3 backend."""

from copy import copy

import torch
from go2_backend import OnlineSQP
from go2_n3_backend import FastHybrid
from go2_sac_env import Go2AugMPCEnvCfg, Go2SACEnv
from go2_tracking_env import TrackingEnv

from crocoddyl_batched_mpc.horizontal import CrawlSpeed, Horizontal, footholds, requested_velocity
from crocoddyl_batched_mpc.result import MPCResult


class HorizontalHybrid(FastHybrid):
    """Keep both QPs full width. Only pack rows that require nonlinear recovery."""

    def attempts(self, args):
        if len(self.warm) <= 8:
            yield from super().attempts(args)
            return
        yield 0, self.first, self.local.forces
        self.height.warm.copy_(self.warm)
        _, r = self.height.compute(*args)
        yield 1, r, self.height.forces
        pending = (~(self.first.usable | r.usable)).nonzero().flatten()
        for ids in pending.split(8):
            self.retry_ids = ids
            n = len(ids)
            index = torch.cat((ids, ids[:1].expand(8 - n)))
            subset = tuple(t.index_select(0, index) for t in args)
            seed = self.warm.index_select(0, index)
            if self.nl is None:
                tracker = copy(self.tracker)
                tracker.batch_size = 8
                self.nl = OnlineSQP(tracker, subset, seed)

            def scatter(t):
                return t.new_zeros((len(self.warm), *t.shape[1:])).index_copy_(0, ids, t[:n])

            for route, (out, f) in enumerate(self.nl.candidates(subset, seed), 2):
                yield (
                    route,
                    MPCResult(
                        *(
                            scatter(t)
                            for t in (
                                out.xs,
                                out.us,
                                out.cost,
                                out.status,
                                out.iterations,
                                out.usable,
                            )
                        )
                    ),
                    scatter(f),
                )
                if out.usable[:n].all():
                    break


def make_env(device, n, record):
    cfg = Go2AugMPCEnvCfg()
    cfg.scene.num_envs = n
    cfg.sim.device = device
    cfg.action_space = 10
    cfg.observation_space = 65
    cfg.episode_length_s = 60.0
    cfg.seed = 37
    return HorizontalEnv(
        cfg,
        [0.5, 0.75, 1.0] * (n // 3) + [0.5, 0.75][: n % 3],
        record=record,
        horizon=5,
        profiles=[2] * n,
        rapid=True,
        flow=True,
    )


class HorizontalEnv(TrackingEnv):
    guard = True
    speed = None
    speed_window = 19
    speed_history = None

    def _reset_idx(self, ids):
        super()._reset_idx(ids)
        if self.speed_history is not None:
            self.speed_history.reset(ids)

    def _obs(self):
        obs = super()._obs()
        if self.speed is not None:
            obs[:, -2:] = requested_velocity(obs[:, :2], self.target, self.speed)
        return obs

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.m = HorizontalHybrid(self.tracking.controller.mpc)
        self.c = Horizontal(self.m.model, self.num_envs, self.cfg.foot_contact_force_threshold)
        self.prev = torch.zeros_like(self.command)
        self.bounds = self.c.twist.new_tensor([0.003, 0.003, 0.001, 0.006, 0.006, 0.008])
        self.action_low = -torch.ones_like(self.prev)
        self.action_high = -self.action_low

    def _pre_physics_step(self, a):
        self.before = self._obs()
        self.identity = torch.stack((self.rows, self.episode, self.episode_length_buf.long()), 1)
        self.prev.copy_(a.clamp(-1, 1))
        self.c.twist.copy_(self.prev[:, :6] * self.bounds)
        self.c.requests.masked_fill_(self.c.requests == 0, 1)
        self.selected = torch.zeros_like(self.rows, dtype=torch.bool)

    def _solve_mpc_control_step(self):
        c = self.c
        due = (c.requests == c.completed) & (c.requests < 4 * c.limit)
        c.requests.add_(due.long())
        first = c.index == 1
        edge = (
            first
            | (c.index == c.period + 1)
            | ((c.index == 2 * c.period + 1) & (c.cycle + 1 < c.limit))
        )
        xy = self._state()[:, :2]
        mm, final, order = footholds(
            xy, self.target, self.previous_stride, self.prev, guard=self.guard, speed=self.speed
        )
        choice = (order[:, None] == c.orders).all(2).long().argmax(1)
        c.choice.copy_(torch.where(edge, choice, c.choice))
        self.selected |= edge
        c.pending.copy_(torch.where(edge, mm, c.pending))
        c.stride_mm.copy_(torch.where(first, mm, c.stride_mm))
        c.limit.copy_(torch.where(edge & final, c.cycle + 2, c.limit))
        self.previous_stride.copy_(torch.where(edge, mm, self.previous_stride))
        anchors = c.anchors.clone()
        tau = self._pending_joint_efforts.clone()
        Go2SACEnv._solve_mpc_control_step(self)
        c.failed |= edge & ((c.stride_mm - mm).abs() > 1e-5)
        if self.traces is not None:
            self.traces.append(
                torch.stack(
                    (
                        edge,
                        c.cycle,
                        xy[:, 0],
                        xy[:, 1],
                        c.stride_mm,
                        (c.anchors - anchors).norm(dim=2).amax(1),
                        (self._pending_joint_efforts - tau).abs().amax(1),
                        self.episode,
                        c.completed,
                    ),
                    1,
                )
            )

    def _get_rewards(self):
        reward = super()._get_rewards() - 3 * self.c.failed.float()
        if self.speed is not None:
            v, cmd = self.transition["velocity"], self.transition["desired"]
            if self.speed_history is None:
                self.speed_history = CrawlSpeed(v, self.speed_window)
            score = self.speed_history.score(v, cmd)
            reward = reward - torch.exp(-(v - cmd).norm(dim=1) / self.vmax) + score
            self.transition["speed_score"] = score
        self.transition.update(
            reward=reward,
            selected=self.selected,
            order=self.c.orders[self.c.choice],
            stable=self.c.stop_ticks.clone(),
            span=self.c.stop.amax(1) - self.c.stop.amin(1),
            events=self.c.events.clone(),
            limit=self.c.limit.clone(),
        )
        return reward
