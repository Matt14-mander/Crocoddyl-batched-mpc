"""Independent, episode-local Go2 flight clocks and rolling five-stage references."""

import torch

from .crawl_tensor import level_ik
from .models.go2_walk import go2_center_of_mass, smoothstep


class RollingContact:
    dynamic = True
    flight = 15
    lead = 22
    horizon = 40

    def __init__(self, model, n, threshold):
        self.model = model
        self.threshold = threshold
        q = model.reference_configuration
        self.rows = torch.arange(n, device=q.device)
        self.window = torch.arange(-2, 8, device=q.device)
        self.offset = torch.arange(self.horizon, device=q.device)
        self.bounds = q.new_tensor([0.5, 0.3, 0.05, 0.3, 0.3, 0.8])
        self.buffers = {}

        def add(names, shape, dtype):
            for name in names.split():
                v = torch.zeros((n, *shape), device=q.device, dtype=dtype)
                self.buffers[name] = v
                setattr(self, name, v)

        add("age transfer", (), torch.long)
        add("start stance touch delay requested_at", (4,), torch.long)
        add("owner", (4, 3), torch.long)
        add("failed stopped", (), torch.bool)
        add("active accepted launched lifted landed airborne", (4,), torch.bool)
        add("anchors origin target segment", (4, 3), q.dtype)
        add("drift peak error", (4,), q.dtype)
        add("twist filtered", (6,), q.dtype)
        add("base source goal", (3,), q.dtype)
        self.reset(self.rows >= 0)

    def reset(self, mask):
        for v in self.buffers.values():
            v[mask] = 0
        self.start[mask] = -1
        self.owner[mask] = -1
        for field in (self.anchors, self.target, self.segment, self.origin):
            field[mask] = self.model.contact_positions
        self.base[mask] = self.model.reference_configuration[:3]
        self.source[mask] = self.base[mask]
        self.goal[mask] = self.base[mask]
        self.transfer[mask] = self.lead

    @property
    def remaining(self):
        return torch.where(
            self.active, (self.start + self.flight - self.age[:, None]).clamp(0, self.flight), 0
        )

    @property
    def eligible(self):
        return ~self.active & (self.stance >= 3) & (self.age[:, None] >= 20) & ~self.failed[:, None]

    def plan(self, offset=None):
        if offset is None:
            offset = self.offset
        phase = self.age[:, None, None] + offset[None, :, None] - self.start[:, None]
        # Overdue touchdown remains unsupported until measured confirmation.
        return ~(
            self.active[:, None]
            & (phase >= 0)
            & ((phase < self.flight) | ((self.age[:, None] - self.start >= self.flight)[:, None]))
        )

    def submit(self, a, identity):
        finite = a.isfinite().all(1)
        self.failed |= ~finite
        self.twist.copy_(torch.where(finite[:, None], a[:, :6].clamp(-1, 1) * self.bounds, 0.0))
        for flag in (self.launched, self.lifted, self.landed):
            flag.zero_()
        # Planar capture point relative to each hip. Limit displacement by reach,
        # not by the difference between the most advanced and trailing feet.
        home = self.model.contact_positions
        yaw = self.twist[:, 5:6]
        turn = torch.stack((-home[:, 1] * yaw, home[:, 0] * yaw), 2)
        xy = self.anchors[:, :, :2] + 0.35 * (self.twist[:, None, :2] + turn)
        step = xy - self.anchors[:, :, :2]
        xy = self.anchors[:, :, :2] + step * (0.15 / step.norm(dim=2, keepdim=True).clamp_min(0.15))
        dest = torch.cat((xy, self.anchors[:, :, 2:]), 2)
        joints = level_ik(self.model, self.base, dest)
        valid = (
            (
                joints.isfinite()
                & (joints >= self.model.lower_limits)
                & (joints <= self.model.upper_limits)
            )
            .view(-1, 4, 3)
            .all(2)
        )
        # Greedy arbitration by request strength. Check every future support set.
        contact = self.plan()
        window = (self.offset >= self.lead) & (self.offset < self.lead + self.flight)
        # Reserve touchdown confirmation and load transfer before a new support pair.
        contact &= ~(
            self.active[:, None]
            & (self.age[:, None, None] + self.offset[None, :, None] >= self.start[:, None])
            & (
                self.age[:, None, None] + self.offset[None, :, None]
                < self.start[:, None] + self.flight + 8
            )
        )
        requested = (a[:, 6:] < 0) & self.eligible & valid
        order = a[:, 6:].argsort(dim=1, stable=True)
        self.accepted.zero_()
        legs = self.offset[:4]
        for j in range(4):
            pick = (legs == order[:, j : j + 1]) & requested
            trial = contact & ~(window[None, :, None] & pick[:, None])
            # Keep a support polygon or a line passing near the body centre.
            count = trial.sum(2)
            midpoint = trial.to(home) @ home[:, :2] / count.clamp_min(1)[:, :, None]
            ok = ((count >= 3) | ((count == 2) & (midpoint.norm(dim=2) < 0.08))).all(1)
            self.accepted |= pick & ok[:, None]
            contact = torch.where(ok[:, None, None], trial, contact)
        new = self.accepted
        self.active |= new
        self.owner.copy_(torch.where(new[:, :, None], identity[:, None], self.owner))
        self.start.copy_(torch.where(new, self.age[:, None] + self.lead, self.start))
        self.requested_at.copy_(torch.where(new, self.age[:, None], self.requested_at))
        self.target.copy_(torch.where(new[:, :, None], dest, self.target))
        for v in (self.touch, self.peak, self.airborne, self.delay):
            v.masked_fill_(new, 0)
        return new.clone()

    def update(self, x, feet, loads, tick):
        # Placeholder substeps after a failure cannot generate new foot events.
        self.active &= ~self.failed[:, None]
        phase = self.age[:, None] - self.start
        # Phase changes only at support boundaries. A pending foot can be
        # accepted during another swing without moving the current support.
        pending = self.active & (phase < 0)
        flying = self.active & (phase >= 0)
        self.transfer += 1
        first = self.start.masked_fill(~pending, 2**40).amin(1)
        next_set = pending & (self.start == first[:, None])
        begin = (
            pending.any(1)
            & ~flying.any(1)
            & (self.transfer >= self.lead)
            & (self.delay.masked_fill(~next_set, 0).sum(1) == 0)
        )
        self.transfer.masked_fill_(begin, 0)
        self.source.copy_(torch.where(begin[:, None], self.base, self.source))
        support = (~next_set).to(x)
        mid = self.anchors[:, :, :2].mean(1)
        com = (self.anchors[:, :, :2] * support[:, :, None]).sum(1) / support.sum(
            1, keepdim=True
        ).clamp_min(1)
        desired = torch.lerp(mid, com, torch.where(next_set.sum(1) == 1, 0.4, 1.0).to(x)[:, None])
        q = self.model.reference_configuration.expand(len(x), -1).clone()
        q[:, :2] = desired
        for _ in range(2):
            q[:, 7:] = level_ik(self.model, q[:, :3], self.anchors)
            q[:, :2] += desired - go2_center_of_mass(self.model, q)[:, :2]
        self.goal.copy_(torch.where(begin[:, None], q[:, :3], self.goal))
        self.start.copy_(
            torch.where(begin[:, None] & next_set, self.age[:, None] + self.lead, self.start)
        )
        queued = pending & ~next_set | (pending & flying.any(1)[:, None])
        self.start += queued.long()
        self.delay += (next_set & begin[:, None]).long()
        self.failed |= (pending & (self.age[:, None] - self.requested_at > 180)).any(1)
        phase = self.age[:, None] - self.start
        launch = self.active & (phase == 0)
        # A late touchdown can invalidate the previously feasible future plan.
        down = loads > self.threshold
        old = self.active & (phase > 0)
        supports = ~(old | launch)
        count = supports.sum(1)
        midpoint = (
            supports.to(x) @ self.model.contact_positions[:, :2] / count.clamp_min(1)[:, None]
        )
        allowed = (count >= 3) | ((count == 2) & (midpoint.norm(dim=1) < 0.08))
        allowed &= (down | old | launch).all(1)
        defer = launch & ~allowed[:, None]
        self.start += defer.long()
        self.delay += defer.long()
        self.failed |= (self.delay > 50).any(1)
        phase = phase - defer.long()
        launch &= ~defer
        self.launched |= launch
        self.origin.copy_(torch.where(launch[:, :, None], feet, self.origin))
        flight = self.active & (phase >= 0)
        dz = feet[:, :, 2] - self.origin[:, :, 2]
        self.peak.copy_(torch.where(flight & ~down, torch.maximum(self.peak, dz), self.peak))
        air = flight & ~down & (dz >= 0.010)
        self.lifted |= air & ~self.airborne
        self.airborne |= air
        landing = flight & (phase >= self.flight)
        self.touch.copy_(torch.where(landing & down & (dz.abs() <= 0.005), self.touch + 1, 0))
        done = landing & (self.touch >= 3) & self.airborne
        self.landed |= done
        self.error.copy_(
            torch.maximum(
                self.error,
                (feet[:, :, :2] - self.target[:, :, :2]).norm(dim=2).masked_fill(~done, 0),
            )
        )
        self.failed |= (landing & ((phase > self.flight + 180) | ~self.airborne)).any(1)
        self.active &= ~done
        self.anchors[:, :, :2].copy_(
            torch.where(done[:, :, None], feet[:, :, :2], self.anchors[:, :, :2])
        )
        self.target.copy_(torch.where(done[:, :, None], self.anchors, self.target))
        self.segment.copy_(
            torch.where((done | (self.age[:, None] == 20))[:, :, None], feet, self.segment)
        )
        support = ~(flight & ~done)
        self.stance.copy_(torch.where(support & down, self.stance + 1, 0))
        self.drift.copy_(
            torch.maximum(
                self.drift,
                (feet - self.segment)
                .norm(dim=2)
                .masked_fill(~support | (self.age[:, None] < 20), 0),
            )
        )
        self.failed |= (self.drift > 0.010).any(1) | (self.error > 0.010).any(1)
        self.failed |= ~(
            x.isfinite().all(1) & feet.isfinite().all((1, 2)) & loads.isfinite().all(1)
        )
        k = phase[:, None] + self.window[None, :, None]
        u = (k.to(x) / self.flight).clamp(0, 1)
        u = torch.where(landing[:, None], 1.0, u)
        ref_feet = torch.lerp(
            self.anchors[:, None], self.target[:, None], smoothstep(u)[:, :, :, None]
        )
        ref_feet[:, :, :, 2] += 0.020 * 64 * (u * (1 - u)) ** 3 * self.active[:, None]
        mask = self.plan(self.window[2:7])
        # Do not preview imminent liftoff while the previous pair is overdue.
        hold = landing & ~done
        mask |= hold.any(1)[:, None, None] & (phase < 0)[:, None]
        points = torch.where(
            ((k[:, 2:7] >= self.flight) & self.active[:, None])[:, :, :, None],
            self.target[:, None],
            self.anchors[:, None],
        )
        # Continuous support-centred guide, with no per-group return phase.
        self.filtered.lerp_(self.twist, 0.055)
        weight = smoothstep(((self.transfer[:, None] + self.window).to(x) / self.lead).clamp(0, 1))
        xyz = torch.lerp(self.source[:, None], self.goal[:, None], weight[:, :, None])
        self.base.copy_(xyz[:, 2])
        joints = level_ik(self.model, xyz, ref_feet)
        bad = (
            ~joints.isfinite()
            | (joints < self.model.lower_limits)
            | (joints > self.model.upper_limits)
        )
        self.failed |= bad.any((1, 2))
        joints = torch.where(bad, self.model.reference_configuration[7:], joints)
        pos = torch.cat((xyz, xyz.new_zeros(len(x), 10, 3), joints), 2)
        v = (pos[:, 2:] - pos[:, :-2]) / 0.04
        acc = (v[:, 2:] - v[:, :-2]) / 0.04
        q = self.model.reference_configuration.expand(len(x), 6, 19).clone()
        q[:, :, :3] = xyz[:, 2:-2]
        q[:, :, 7:] = joints[:, 2:-2]
        ref = torch.cat((q, v[:, 1:-1]), 2)
        ref[:, :, 19:22] += self.filtered[:, None, :3]
        ref[:, :, 22:25] = self.filtered[:, None, 3:]
        self.age += 1
        preload = landing & ~done & (dz.abs() <= 0.005)
        return (
            ref,
            acc[:, :5],
            mask,
            points,
            preload * (phase - self.flight + 1).clamp(0, 25).to(x) * 0.2,
        )
