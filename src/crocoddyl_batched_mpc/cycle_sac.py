"""Asynchronous SAC transitions at actual crawl cycle boundaries."""

import torch

from .sac import Replay


def observe(x, goal, left):
    # Local position (m), goal (mm), cycles left, centered mean remaining stride.
    return torch.stack(
        (x[:, 0], goal, left, ((goal - x[:, 0] * 1000) / left.clamp_min(1) - 20) / 2), 1
    ).float()


class CycleReplay(Replay):
    keys = Replay.keys + ("start", "end", "stride_mm", "landings")

    def draw(self, stratified):
        raise ValueError("use sample() for scalar cycle actions")


class CycleCollector:
    """One outstanding action per row. Pre-launch standing is outside the MDP."""

    def __init__(self, env, policy, replay):
        if not env.c.dynamic:
            raise ValueError("requires rolling crawl")
        if getattr(env.c, "fast", False):
            raise ValueError("L2 cycle replay requires 18-22 mm actions")
        self.env, self.policy, self.replay = env, policy, replay
        r = env.rows
        self.live = torch.zeros_like(r, dtype=torch.bool)
        self.start = torch.zeros_like(r)
        self.obs = env.prev.new_zeros(len(r), 4)
        self.total = env.prev.new_zeros(len(r))
        self.action = self.total.clone()
        self.identity = r.new_zeros(len(r), 3)
        self.emitted = []
        self.edge = self.live.clone()
        self.at = self.start.clone()
        self.state = self.obs.clone()
        self.applied = self.action.clone()
        self.bad = self.live.clone()

    def reset(self, ids):
        # Keep the audit failure latch across episodes.
        for buf in (
            self.live,
            self.total,
            self.start,
            self.action,
            self.identity,
            self.obs,
            self.at,
            self.edge,
            self.state,
            self.applied,
        ):
            buf[ids] = 0

    @torch.no_grad()
    def propose(self, x):
        env = self.env
        c = env.c
        first = c.index == 1
        switch = (c.index == 531) | ((c.index == 1061) & (c.cycle + 1 < c.limit))
        mask = first | switch
        # One synchronization to compact asynchronous policy requests.
        ids = mask.nonzero().flatten()
        if not len(ids):
            return
        self.bad |= mask & (self.edge | (first == self.live))
        self.edge |= mask
        self.at[ids] = env.physics_ticks
        left = c.limit - c.cycle - switch.long()
        self.state[ids] = observe(x, env.goal, left)[ids]
        a = self.policy(self.state[ids], ids)
        if a.shape != (len(ids), 1):
            raise ValueError("expected [active,1] cycle action")
        self.bad[ids] |= ~a[:, 0].isfinite() | (a[:, 0].abs() > 1)
        mm = 20 + 2 * a[:, 0].nan_to_num().clamp(-1, 1).double()
        c.pending[ids] = mm
        c.stride_mm[ids] = torch.where(first[ids], mm, c.stride_mm[ids])
        c.plan[ids] = c.plan[ids] // 5 * 5 + c.stride_mm[ids].long() - 18
        self.applied[ids] = mm.float()

    def check(self):
        c = self.env.c
        expected = torch.where(self.edge, self.applied, 20 + 2 * self.action)
        self.bad |= (self.live | self.edge) & ((expected - c.stride_mm).abs() > 1e-5)

    def emit(self, mask, nxt, end, terminated, truncated, completed):
        ids = mask.nonzero().flatten()
        if not len(ids):
            return
        a = self.action[ids, None]
        batch = dict(
            obs=self.obs[ids],
            action=a,
            reward=self.total[ids],
            next_obs=nxt[ids],
            terminated=terminated[ids],
            truncated=truncated[ids],
            identity=self.identity[ids],
            start=self.start[ids],
            end=end[ids],
            stride_mm=20 + 2 * a[:, 0],
            landings=completed[ids],
        )
        self.replay.add(batch)
        self.emitted.append(batch)

    def finish(self, s):
        # Called before Isaac Lab resets. Split a crossing 4 Hz reward at the
        # actual physics tick. The terminal bonus belongs to the final interval.
        env = self.env
        self.emitted = []
        k = env.cfg.decimation
        end = torch.full_like(self.start, env.physics_ticks)
        frac = (self.at - (end - k)).float() / k
        goal = env.goal * 0.001
        before = (
            (goal - s["obs"][:, 0]).abs() - (goal - self.state[:, 0]).abs()
        ) * 100 - 0.005 * frac
        self.total += torch.where(self.edge, before, s["reward"]) * self.live
        no = torch.zeros_like(self.live)
        self.emit(self.edge & self.live, self.state, self.at, no, no, s["completed"])
        self.bad |= self.live & (self.identity[:, 1] != env.episode)
        self.live |= self.edge
        self.start.copy_(torch.where(self.edge, self.at, self.start))
        self.obs.copy_(torch.where(self.edge[:, None], self.state, self.obs))
        self.action.copy_(torch.where(self.edge, (self.applied - 20) / 2, self.action))
        self.total.copy_(torch.where(self.edge, s["reward"] - before, self.total))
        identity = torch.stack((env.rows, env.episode, env.c.cycle), 1)
        self.identity.copy_(torch.where(self.edge[:, None], identity, self.identity))
        done = s["terminated"] | s["truncated"]
        left = env.c.limit - env.c.cycle
        # A timeout can interrupt a stride. Count the unfinished cycle for
        # bootstrapping, while a completed terminal cycle has no moves left.
        nxt = observe(s["next_obs"], env.goal, left - s["terminated"].long())
        self.emit(done & self.live, nxt, end, s["terminated"], s["truncated"], s["completed"])
        self.live &= ~done
        self.edge.zero_()
