"""Per-foot negative injection requests with measured touchdown and load recovery."""

import torch

from .crawl_tensor import level_ik
from .horizontal import placement_delta
from .models.go2_walk import go2_center_of_mass, smoothstep


class Independent:
    dynamic = True
    maximum = 100
    cycles = 1
    last = 80
    start = 22
    land = 37
    center = 59

    recovery_ticks = 20

    def __init__(self, model, n, threshold, *, recenter_after=20):
        if type(recenter_after) is not int or not 1 <= recenter_after <= self.recovery_ticks:
            raise ValueError("recenter_after must be an integer in [1, 20]")
        self.recenter_after = recenter_after
        self.model = model
        self.threshold = threshold
        q = model.reference_configuration
        self.rows = torch.arange(n, device=q.device)
        self.window = torch.arange(-2, 8, device=q.device)
        self.bounds = q.new_tensor([0.003, 0.003, 0.001, 0.006, 0.006, 0.008])
        self.buffers = {}

        def allocate(names, shape, dtype):
            for name in names.split():
                self.buffers[name] = torch.zeros((n, *shape), dtype=dtype, device=q.device)

        allocate(
            "index requests completed age plan wait stable touch stop_ticks refused", (), torch.long
        )
        allocate("owner", (3,), torch.long)
        allocate("busy confirmed failed stopped ready", (), torch.bool)
        allocate("moving accepted", (4,), torch.bool)
        allocate("anchors segment origin target nominal requested", (4, 3), q.dtype)
        allocate("drift peak error", (4,), q.dtype)
        allocate("shift base", (3,), q.dtype)
        allocate("twist", (6,), q.dtype)
        allocate("stop", (50,), q.dtype)
        vars(self).update(self.buffers)
        self.reset(self.rows >= 0)

    def reset(self, mask):
        for value in self.buffers.values():
            value.masked_fill_(mask.view(-1, *([1] * (value.ndim - 1))), 0)
        for value in (self.anchors, self.nominal, self.target):
            value.copy_(torch.where(mask[:, None, None], self.model.contact_positions, value))
        self.base.copy_(
            torch.where(mask[:, None], self.model.reference_configuration[:3], self.base)
        )

    def submit(self, action, identity):
        finite = torch.isfinite(action).all(1)
        request = action[:, 6:] < 0
        count = request.sum(1)
        valid = (count == 1) | (
            (count == 2) & (request[:, 0] == request[:, 3]) & (request[:, 1] == request[:, 2])
        )
        eligible = ~self.busy & self.ready & ~self.failed & ~self.stopped
        stride = 0.02 + action[:, 0:1].clamp(-1, 1) * 0.008
        dest = self.nominal.clone()
        dest[:, :, 0] += request * stride
        span = dest[:, :, 0] - self.model.contact_positions[:, 0]
        safe = (span.amax(1) - span.amin(1)) <= 0.045
        new = eligible & valid & finite & safe
        self.refused += ((count > 0) & ~new).long()
        self.twist.copy_(
            torch.where(finite[:, None], action[:, :6].clamp(-1, 1) * self.bounds, 0.0)
        )
        self.accepted.copy_(new[:, None] & request)
        self.moving.copy_(torch.where(new[:, None], request, self.moving))
        self.owner.copy_(torch.where(new[:, None], identity, self.owner))
        self.requests += new.long()
        self.busy |= new
        for value in (self.confirmed, self.wait, self.touch, self.stable, self.stop_ticks):
            value.masked_fill_(new, 0)
        self.peak.masked_fill_(new[:, None], 0)
        self.target.copy_(torch.where(new[:, None, None], dest, self.target))
        self.requested.copy_(torch.where(new[:, None, None], dest, self.requested))
        # Project the mass centre towards the remaining support polygon.
        support = (~request).to(self.base)
        centre = (self.anchors[:, :, :2] * support[:, :, None]).sum(1) / support.sum(
            1, keepdim=True
        ).clamp_min(1)
        midpoint = self.anchors[:, :, :2].mean(1)
        desired = torch.lerp(
            midpoint, centre, torch.where(count == 1, 0.40, 1.0).to(centre)[:, None]
        )
        q = self.model.reference_configuration.expand(len(action), -1).clone()
        q[:, :2] = desired
        for _ in range(3):
            q[:, 7:] = level_ik(self.model, q[:, :3], self.anchors)
            q[:, :2] += desired - go2_center_of_mass(self.model, q)[:, :2]
        self.shift.copy_(torch.where(new[:, None], q[:, :3], self.shift))
        return self.accepted.clone()

    def update(self, x, feet, loads, tick):
        i = self.index
        loaded = loads > self.threshold
        down = loaded.all(1)
        self.ready.copy_(down & (self.age >= 20))
        lift = self.busy & (i == self.start)
        swing = self.busy & (i >= self.start) & (i < self.land)
        landing = self.busy & (i == self.land)
        self.origin.copy_(torch.where(lift[:, None, None], feet, self.origin))
        # Lock bounded placement compensation only on legs that leave the floor.
        delta = placement_delta(feet[:, :, :2], self.nominal[:, :, :2], cap=0.004)
        self.target[:, :, :2] += (lift[:, None] & self.moving)[:, :, None] * delta
        dz = feet[:, :, 2] - self.origin[:, :, 2]
        support = (loaded == ~self.moving).all(1)
        self.peak.copy_(
            torch.where(
                (swing & support)[:, None] & self.moving, torch.maximum(self.peak, dz), self.peak
            )
        )
        # Early centring overlaps the load check, never the next swing.
        recovering = self.busy & (i >= self.land) & (self.stable < self.recovery_ticks)
        self.wait += recovering.long()
        near = (dz.abs() <= 0.005) | ~self.moving
        self.touch.copy_(torch.where(landing & down & near.all(1), self.touch + 1, 0))
        gained = landing & ~self.confirmed & (self.touch >= 3)
        self.confirmed |= gained
        self.stable.copy_(
            torch.where(
                recovering & self.confirmed, torch.where(down, self.stable + 1, 0), self.stable
            )
        )
        done = recovering & (self.stable == self.recovery_ticks)
        change = self.moving & gained[:, None]
        error = (
            (feet[:, :, 0] - self.origin[:, :, 0])
            - (self.requested[:, :, 0] - self.nominal[:, :, 0])
        ).abs()
        self.error.copy_(torch.maximum(self.error, error.masked_fill(~change, 0)))
        self.failed |= recovering & ((self.wait > 180) | ((self.peak < 0.010) & self.moving).any(1))
        self.failed |= (self.error > 0.010).any(1)
        self.failed |= ~(
            x.isfinite().all(1) & feet.isfinite().all((1, 2)) & loads.isfinite().all(1)
        )
        self.segment.copy_(
            torch.where((change | (self.age == 20)[:, None])[:, :, None], feet, self.segment)
        )
        self.anchors[:, :, :2].copy_(
            torch.where(change[:, :, None], feet[:, :, :2], self.anchors[:, :, :2])
        )
        unsupported = swing | (landing & ~self.confirmed)
        drift = (
            (feet - self.segment)
            .norm(dim=2)
            .masked_fill((self.age < 20)[:, None] | (unsupported[:, None] & self.moving), 0)
        )
        self.drift.copy_(torch.maximum(self.drift, drift))
        self.failed |= (self.drift > 0.010).any(1)
        self.completed += done.long()
        preload = landing & ~self.confirmed & near.all(1) & (loaded | self.moving).all(1)
        load = self.moving * (preload * self.wait).to(x).clamp_max(25)[:, None] * 0.2
        hold = (landing & (self.stable < self.recenter_after)) | (
            recovering & ~done & (i >= self.center - 1)
        )
        ref, acc, mask, points = self.preview(hold, unsupported)
        self.age += 1
        self.index += (self.busy & ~hold).long()
        end = self.busy & (self.index >= self.center)
        self.nominal.copy_(torch.where(end[:, None, None], self.requested, self.nominal))
        self.base[:, 0].copy_(torch.where(end, self.nominal[:, :, 0].mean(1), self.base[:, 0]))
        self.busy &= ~end
        self.index.masked_fill_(end, 0)
        self.moving.masked_fill_(end[:, None], False)
        good = (
            ~self.busy
            & down
            & (x[:, 19:22].norm(dim=1) <= 0.01)
            & (x[:, 22:25].norm(dim=1) <= 0.04)
            & (x[:, 25:].abs().amax(1) <= 0.1)
        )
        self.stop_ticks.copy_(torch.where(good, self.stop_ticks + 1, 0))
        self.stop[:, tick % 50] = x[:, 0]
        return ref, acc, mask, points, load

    def preview(self, hold, unsupported):
        k = self.index[:, None] + self.window
        w = smoothstep((k.to(self.base) / self.start).clamp(0, 1))
        u = ((k.to(self.base) - self.start) / (self.land - self.start)).clamp(0, 1)
        z = smoothstep(((k.to(self.base) - self.land) / (self.center - self.land)).clamp(0, 1))
        centre = self.base.clone()
        centre[:, 0] = self.target[:, :, 0].mean(1)
        xyz = torch.lerp(self.base[:, None], self.shift[:, None], w[:, :, None])
        xyz = torch.lerp(xyz, centre[:, None], z[:, :, None])
        xyz = torch.where(self.busy[:, None, None], xyz, self.base[:, None])
        moving = self.moving & ~self.confirmed[:, None]
        feet = torch.lerp(
            self.anchors[:, None],
            self.target[:, None],
            smoothstep(u)[:, :, None, None] * moving[:, None, :, None],
        )
        feet[:, :, :, 2] += 0.020 * 64 * (u * (1 - u))[:, :, None] ** 3 * moving[:, None]
        joints = level_ik(self.model, xyz, feet)
        self.failed |= (
            (joints < self.model.lower_limits)
            | (joints > self.model.upper_limits)
            | ~joints.isfinite()
        ).any((1, 2))
        pos = torch.cat((xyz, xyz.new_zeros(len(xyz), 10, 3), joints), 2)
        v = (pos[:, 2:] - pos[:, :-2]) / 0.04
        acc = (v[:, 2:] - v[:, :-2]) / 0.04
        q = self.model.reference_configuration.expand(len(xyz), 6, 19).clone()
        q[:, :, :3] = xyz[:, 2:-2]
        q[:, :, 7:] = joints[:, 2:-2]
        ref = torch.cat((q, v[:, 1:-1]), 2)
        ref = torch.where(hold[:, None, None], ref[:, :1], ref)
        ref[:, :, 19:].masked_fill_(hold[:, None, None], 0.0)
        ref[:, :, 19:25] += self.twist[:, None]
        acc = acc[:, :5].masked_fill(hold[:, None, None], 0.0)
        ids = k[:, 2:7]
        air = (ids >= self.start) & (ids < self.land) & self.busy[:, None]
        air[:, 0] = unsupported
        air = torch.where(hold[:, None], unsupported[:, None], air)
        mask = ~(air[:, :, None] & self.moving[:, None])
        future = mask & (~mask).long().cumsum(1).bool()
        points = torch.where(future[:, :, :, None], self.target[:, None], self.anchors[:, None])
        return ref, acc, mask, points
