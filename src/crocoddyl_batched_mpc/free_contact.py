"""Guarded single-swing scheduler. Frame indices are local to each robot."""

import torch

from .locomotion import FlightPlan, transfer_library


class FreeContact:
    dynamic = True
    cycles = 1

    def __init__(self, model, count, threshold, horizon=2):
        self.model = model
        self.threshold = threshold
        d = model.device
        self.rows = torch.arange(count, device=d)
        self.legs = torch.arange(4, device=d)
        self.window = torch.arange(horizon + 1, device=d)
        self.start = 25
        self.land = self.start + 25
        flight = FlightPlan(count, d, nodes=60, injection=self.start, duration=25)
        self.table = transfer_library(model, flight, 0.02, recovery=1, center=25)
        self.last = self.table.size(1)
        self.bounds = self.table.new_tensor([0.003, 0.003, 0.001, 0.006, 0.006, 0.008])
        self.buffers = {}
        for key in "age index requests completed plan wait stable touch".split():
            self.buffers[key] = torch.zeros_like(self.rows)
        for key in "busy failed stopped confirmed".split():
            self.buffers[key] = torch.zeros_like(self.rows, dtype=torch.bool)
        for key, shape in dict(
            anchors=(4, 3), segment=(4, 3), drift=(4,), origin=(3,), peak=(), twist=(6,)
        ).items():
            self.buffers[key] = self.table.new_zeros(count, *shape)
        self.buffers["owner"] = self.rows.new_zeros(count, 3)
        self.buffers["events"] = self.rows.new_zeros(count, 3, 4)
        vars(self).update(self.buffers)
        self.reset(self.rows >= 0)

    def reset(self, mask):
        for t in self.buffers.values():
            t.masked_fill_(mask.view(-1, *([1] * (t.ndim - 1))), 0)
        self.anchors.copy_(
            torch.where(mask[:, None, None], self.model.contact_positions, self.anchors)
        )

    def submit(self, a, identity):
        self.events.zero_()
        self.twist.copy_(a[:, :6] * self.bounds)
        chi = a[:, 6:]
        leg = chi.argmin(1)
        requested = chi < 0
        eligible = ~self.busy & (self.age >= 20)
        accepted = requested & (self.legs == leg[:, None]) & eligible[:, None]
        new = accepted.any(1)
        self.owner.copy_(torch.where(new[:, None], identity, self.owner))
        self.plan.copy_(torch.where(new, leg, self.plan))
        self.busy |= new
        self.requests += new.long()
        for t in (self.wait, self.stable, self.touch, self.peak, self.confirmed):
            t.masked_fill_(new, 0)
        return accepted, eligible

    def update(self, x, feet, loads, tick):
        i = self.index
        moving = self.legs == self.plan[:, None]
        foot = feet[self.rows, self.plan]
        loaded = loads > self.threshold
        down = loaded.all(1)
        lift = self.busy & (i == self.start)
        swing = self.busy & (i >= self.start) & (i < self.land)
        landing = self.busy & (i == self.land)
        self.origin.copy_(torch.where(lift[:, None], foot, self.origin))
        dz = foot[:, 2] - self.origin[:, 2]
        tripod = (loaded == ~moving).all(1)
        self.peak.copy_(torch.where(swing & tripod, torch.maximum(self.peak, dz), self.peak))
        self.wait += landing.long()
        near = dz.abs() <= 0.005
        self.touch.copy_(torch.where(landing & near & down, self.touch + 1, 0))
        gained = landing & ~self.confirmed & (self.touch >= 3)
        self.confirmed |= gained
        self.stable.copy_(
            torch.where(
                landing & self.confirmed, torch.where(down, self.stable + 1, 0), self.stable
            )
        )
        done = landing & (self.stable == 20)
        self.failed |= (landing & ((self.peak < 0.010) | (self.wait > 180))) | (
            gained & ((foot[:, 0] - self.origin[:, 0]).abs() > 0.010)
        )
        self.failed |= (
            ~torch.isfinite(x).all(1)
            | ~torch.isfinite(feet).all((1, 2))
            | ~torch.isfinite(loads).all(1)
        )
        change = moving & gained[:, None]
        self.anchors[..., :2].copy_(
            torch.where(change[..., None], feet[..., :2], self.anchors[..., :2])
        )
        self.segment.copy_(
            torch.where((change | (self.age == 20)[:, None])[..., None], feet, self.segment)
        )
        unsupported = swing | (landing & ~self.confirmed)
        drift = (
            (feet - self.segment)
            .norm(dim=2)
            .masked_fill((self.age < 20)[:, None] | (unsupported[:, None] & moving), 0.0)
        )
        self.drift.copy_(torch.maximum(self.drift, drift))
        self.failed |= (self.drift > 0.010).any(1)
        self.events += (
            torch.stack((lift, swing & tripod & (dz >= 0.01), done), 1)[:, :, None]
            * moving[:, None]
        )
        self.completed += done.long()
        preload = landing & ~self.confirmed & near & (loaded | moving).all(1)
        load = moving * (preload * self.wait).to(x).clamp_max(25)[:, None] * 0.2
        hold = landing & ~done
        k = i[:, None] + self.window
        profile = self.table[self.plan[:, None], k.clamp_max(self.last - 1)]
        profile.masked_fill_((~self.busy[:, None] | (k >= self.last))[..., None], 0.0)
        ref = self.model.standing_state + profile[..., :37]
        acc = profile[:, :-1, 37:].clone()
        ref = torch.where(hold[:, None, None], ref[:, :1], ref)
        ref[..., 19:].masked_fill_(hold[:, None, None], 0.0)
        acc.masked_fill_(hold[:, None, None], 0.0)
        ref[..., 19:25] += self.twist[:, None]
        free = (k[:, :-1] >= self.start) & (k[:, :-1] < self.land) & self.busy[:, None]
        free[:, 0] = unsupported
        free = torch.where(hold[:, None], unsupported[:, None], free)
        mask = ~(free[..., None] & moving[:, None])
        points = self.anchors[:, None].expand(-1, mask.size(1), -1, -1)
        self.age += 1
        self.index += (self.busy & ~hold).long()
        self.busy &= self.index < self.last
        self.index.masked_fill_(~self.busy, 0)
        return ref, acc, mask, points, load
