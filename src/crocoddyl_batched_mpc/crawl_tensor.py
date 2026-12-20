"""Fixed 50 Hz Go2 crawl, asynchronous device-side clocks and moving anchors."""

import torch

from .models.go2_walk import go2_center_of_mass, smoothstep


def level_ik(model, base, feet):
    """Analytic IK for level Go2 in the negative-knee branch, arbitrary leading axes.

    Infeasible geometry produces NaN, rather than clamping to a different foot target.
    """
    x, y, z = (feet - base[..., None, :] - model.translations[::3]).unbind(-1)
    side = model.translations[1::3, 1]
    thigh = -model.translations[2::3, 2]
    shank = -model.foot_offsets[:, 2]
    down = (y.square() + z.square() - side.square()).sqrt()
    hip = torch.atan2(y * down + z * side, y * side - z * down)
    knee = -torch.acos(
        (x.square() + down.square() - thigh.square() - shank.square()) / (2 * thigh * shank)
    )
    pitch = torch.atan2(-x, down) - torch.atan2(shank * knee.sin(), thigh + shank * knee.cos())
    return torch.stack((hip, pitch, knee), -1).flatten(-2)


def templates(
    model,
    strides,
    mirrored,
    *,
    shift_ticks=50,
    swing_ticks=50,
    land_ticks=20,
    support=0.75,
    order=None,
):
    """Generate nominal two-cycle transfer, swing and center samples in parallel."""
    if model.dt != 0.02:
        raise ValueError("crawl requires 20 ms nodes")
    q = model.reference_configuration
    device = q.device
    if order is None:
        order = torch.tensor([2, 0, 3, 1], device=device) ^ mirrored[:, None].long()
    seq = order.repeat(1, 2)
    foot = torch.arange(4, device=device)
    moving = seq[:, :, None] == foot
    before = moving.long().cumsum(1) - moving.long()
    anchors = model.contact_positions.expand(len(seq), 8, 4, 3).clone()
    anchors[..., 0] += before * strides[:, None, None]
    edge = ((seq[:, :, None] ^ 1) == foot) | ((seq[:, :, None] ^ 2) == foot)
    centroid = (anchors[..., :2] * (~moving)[..., None]).sum(2) / 3
    midpoint = (anchors[..., :2] * edge[..., None]).sum(2) / 2
    desired = torch.lerp(midpoint, centroid, support)
    bases = q.expand(len(seq), 8, 19).clone()
    bases[..., :2] = desired
    for _ in range(3):
        bases[..., 7:] = level_ik(model, bases[..., :3], anchors)
        bases[..., :2] += desired - go2_center_of_mass(model, bases)[..., :2]
    center = q[:3].expand(len(seq), 2, 3).clone()
    center[..., :2] = model.contact_positions[:, :2].mean(0)
    center[..., 0] += strides[:, None] * torch.arange(1, 3, device=device)
    targets = torch.cat(
        (
            q[:3].expand(len(seq), 1, 3),
            bases[:, :4, :3],
            center[:, :1],
            bases[:, 4:, :3],
            center[:, 1:],
        ),
        1,
    )
    slot_size = shift_ticks + swing_ticks + land_ticks
    period = 4 * slot_size + shift_ticks
    k = torch.arange(2 * period + 21, device=device)
    tick = (k - 1).clamp(0, 2 * period - 1)
    cycle = tick // period
    slot = tick % period // slot_size
    phase = tick % period % slot_size
    j = cycle * 5 + slot
    weight = smoothstep(((phase + 1).to(q) / shift_ticks).clamp_max(1))
    weight[0] = 0
    body = torch.lerp(targets[:, j], targets[:, j + 1], weight[None, :, None])
    move = (slot < 4) & (k > 0) & (k <= 2 * period)
    swing = move & (phase >= shift_ticks) & (phase < shift_ticks + swing_ticks)
    land = move & (phase >= shift_ticks + swing_ticks)
    idx = cycle * 4 + slot.clamp_max(3)
    leg = seq[:, idx]
    active = moving[:, idx]
    contact = ~(active & swing[None, :, None])
    placed = anchors[:, idx].clone()
    placed[..., 0] += active * (land | (slot == 4))[None, :, None] * strides[:, None, None]
    feet = placed.clone()
    s = ((phase.to(q) - shift_ticks) / swing_ticks).clamp(0, 1)
    flying = ~contact
    feet[..., 0] += flying * smoothstep(s)[None, :, None] * strides[:, None, None]
    feet[..., 2] += flying * (0.02 * 64 * s**3 * (1 - s) ** 3)[None, :, None]
    return body, feet, placed, contact, leg, move & (phase < shift_ticks), swing, land


def forward_profiles(body, period, shift, swing, land):
    """Ease longitudinal motion to rest during variable contact recovery."""
    k = torch.arange(body.shape[1], device=body.device)
    cycle = (k - 1).clamp(0, 2 * period - 1) // period
    local = (k - cycle * period).clamp_max(period)
    slot = shift + swing + land
    j = (local // slot).clamp_max(3)
    phase = ((local - j * slot).to(body) / (shift + swing)).clamp_max(1)
    fraction = (j + smoothstep(phase)) / 4
    straight = torch.lerp(
        body[:, cycle * period, 0], body[:, (cycle + 1) * period, 0], fraction[None]
    )
    return torch.stack((body[..., 0], torch.lerp(body[..., 0], straight, 0.6), straight))


class TensorCrawl:
    """Straight trials with optional rolling second cycle and row-local device clocks."""

    measured = False

    def __init__(
        self,
        model,
        count,
        threshold,
        horizon=5,
        *,
        continuous=False,
        cycles=2,
        fast=False,
        profiles=None,
        rapid=False,
        flow=False,
    ):
        if cycles < 2 or (cycles != 2 and not continuous):
            raise ValueError("extended trials require continuous strides and >=2 cycles")
        if fast and cycles <= 2:
            raise ValueError("fast crawl needs rolling cycles")
        self.fast = fast
        self.flow = flow
        if flow and not rapid:
            raise ValueError("recovery motion requires rapid timing")
        self.shift, self.swing, self.land = (30, 25, 14) if fast else (50, 50, 20)
        if rapid:
            if not fast:
                raise ValueError("rapid requires fast crawl")
            self.shift, self.swing, self.land = 14, 15, 1
        self.period = 4 * (self.shift + self.swing + self.land) + self.shift
        self.last = 2 * self.period + 20
        self.minimum, self.spacing = (20, 15) if fast else (18, 1)
        if rapid:
            self.spacing = 20
        self.maximum = self.minimum + 4 * self.spacing
        self.cycles = cycles
        self.dynamic = cycles > 2
        self.model = model
        self.threshold = threshold
        self.n = count
        self.h = horizon
        d = model.device
        q = model.reference_configuration
        strides = (
            torch.linspace(self.minimum, self.maximum, 5, device=d, dtype=q.dtype).repeat(2) * 0.001
        )
        self.continuous = continuous
        self.stride_mm = q.new_zeros(count)
        self.table = templates(
            model,
            strides,
            torch.arange(10, device=d) >= 5,
            shift_ticks=self.shift,
            swing_ticks=self.swing,
            land_ticks=self.land,
            support=0.46 if flow else (0.52 if fast else 0.75),
        )
        self.forward = None
        if profiles is not None:
            if not fast or len(profiles) != count or not set(profiles) <= {0, 1, 2}:
                raise ValueError("expected one fast crawl profile per row")
            self.forward = forward_profiles(
                self.table[0], self.period, self.shift, self.swing, self.land
            )
            self.profile = torch.tensor(profiles, device=d)
        self.rows = torch.arange(count, device=d)
        self.legs = torch.arange(4, device=d)
        self.window = torch.arange(-2, horizon + 3, device=d)
        self.events = q.new_zeros(count, cycles * 4, 6)
        if self.dynamic:
            self.limit = self.rows.new_full((count,), cycles)
            self.pending = q.new_zeros(count)
            self.travel = q.new_zeros(count)
            self.translation = q.new_zeros(count)
            self.cycle = self.rows.new_zeros(count)
            self.segment_peak = q.new_zeros(count, 4)
            self.past_drift = q.new_zeros(count, 4)
        self.anchors = model.contact_positions.expand(count, 4, 3).clone()
        self.offset = q.new_zeros(count, 4, 2)
        self.segment = torch.zeros_like(self.anchors)
        self.drift = q.new_zeros(count, 4)
        self.base = q.new_zeros(count, 3)
        self.origin = q.new_zeros(count, 3)
        self.stop = q.new_zeros(count, 50)
        self.peak = q.new_zeros(count)
        self.dx = q.new_zeros(count)
        self.aligned = self.rows.new_zeros(count, 4)
        for key in (
            "age",
            "index",
            "requests",
            "completed",
            "plan",
            "wait",
            "touch",
            "stable",
            "lift",
            "stop_ticks",
        ):
            setattr(self, key, torch.zeros_like(self.rows))
        for key in ("confirmed", "stopped", "failed"):
            setattr(self, key, torch.zeros(count, device=d, dtype=torch.bool))
        self.buffers = {
            k: v
            for k, v in vars(self).items()
            if isinstance(v, torch.Tensor)
            and k not in ("rows", "legs", "window", "forward", "profile")
        }

    def reset(self, mask):
        for x in self.buffers.values():
            x.masked_fill_(mask.view(self.n, *([1] * (x.ndim - 1))), 0)
        self.anchors.copy_(
            torch.where(mask[:, None, None], self.model.contact_positions, self.anchors)
        )
        if self.dynamic:
            self.limit.masked_fill_(mask, self.cycles)

    def submit(self, a):
        if a.shape != (self.n, 10):
            raise ValueError("expected [B,10]")
        raw = a[:, 0].double() * 576
        if self.continuous:
            # plan selects the lower template and mirror. Keep the fractional
            # distance through preview, landing alignment and future contacts.
            mm = raw.nan_to_num(20.0).clamp(self.minimum, self.maximum)
            locked = self.requests > 0
            self.failed |= (raw - mm).abs() > 1e-5
            if self.dynamic:
                self.pending.copy_(mm)
                self.failed |= (self.limit < 2) | (self.limit > self.cycles)
            else:
                self.failed |= locked & ((mm - self.stride_mm).abs() > 1e-5)
            self.stride_mm.copy_(torch.where(locked, self.stride_mm, mm))
            slot = self.stride_slot().long()
        else:
            stride = (raw * 1000).round()
            slot = (stride / 1000).round().long() - 18
            self.failed |= (stride != (slot + 18) * 1000) | (
                (self.age > 0) & (slot != self.plan % 5)
            )
        legs = a[:, 6:] < 0
        req = legs.any(1)
        selected = legs.long().argmax(1)
        self.failed |= (
            ~a.isfinite().all(1)
            | (a.abs() > 1).any(1)
            | (a[:, 1:6] != 0).any(1)
            | (slot < 0)
            | (slot > 4)
            | (legs.sum(1) > 1)
        )
        self.plan.copy_(
            torch.where(self.requests == 0, slot.clamp(0, 4) + 5 * (selected == 3), self.plan)
        )
        j = self.requests % 4
        expected = ((1 - j % 2) * 2 + j // 2) ^ (self.plan // 5)
        self.failed |= req & (
            (selected != expected)
            | (self.requests != self.completed)
            | (self.requests >= (4 * self.limit if self.dynamic else 8))
        )
        self.requests += req.long()

    def stride_slot(self):
        return (self.stride_mm - self.minimum) / self.spacing

    def sample_geometry(self, table, p, k):
        low = table[p, k]
        if not self.continuous:
            return low
        upper = p + (p % 5 < 4).long()
        alpha = self.stride_slot().frac()
        out = torch.lerp(low, table[upper, k], alpha.view(self.n, *([1] * (low.ndim - 1))))
        if self.dynamic:
            out[..., 0] += self.translation.view(self.n, *([1] * (low.ndim - 2)))
        return out

    def _advance_cycle(self):
        # Reuse the second template, whose start is centered (unlike node zero).
        # Preserve world anchors and relative touchdown corrections across wraps.
        wrap = (self.index == 2 * self.period + 1) & (self.cycle + 1 < self.limit)
        edge = (self.index == self.period + 1) | wrap
        self.failed |= edge & (
            (self.completed != 4 * (self.cycle + 1)) | (self.requests != self.completed + 1)
        )
        self.travel += edge * self.stride_mm * 0.001
        self.stride_mm.copy_(torch.where(edge, self.pending, self.stride_mm))
        self.translation.copy_(
            torch.where(edge, self.travel - self.stride_mm * 0.001, self.translation)
        )
        self.plan.copy_(
            torch.where(edge, self.plan // 5 * 5 + self.stride_slot().long(), self.plan)
        )
        self.index -= wrap.long() * self.period
        self.aligned -= wrap[:, None].long() * self.period
        self.cycle += edge.long()

    def update(self, x, feet, loads, tick):
        if self.dynamic:
            self._advance_cycle()
        body, targets, placed, contacts, legs, shift, swing, land = self.table
        p, i = self.plan, self.index
        leg = legs[p, i]
        moving = self.legs == leg[:, None]
        loaded = loads > self.threshold
        all_down = loaded.all(1)
        foot = feet[self.rows, leg]
        start = i == 0
        hold = start & ((self.age < 20) | (self.requests == 0))
        begin = start & ~hold
        self.failed |= (
            ~x.isfinite().all(1)
            | ~loads.isfinite().all(1)
            | ~feet.isfinite().all((1, 2))
            | (begin & ~all_down)
            | (shift[i] & (self.requests <= self.completed))
        )
        self.base.copy_(torch.where(begin[:, None], x[:, :3], self.base))
        lift = swing[i] & ~swing[(i - 1).clamp_min(0)]
        self.origin.copy_(torch.where(lift[:, None], foot, self.origin))
        self.lift.masked_fill_(lift, tick)
        for z in (self.peak, self.wait, self.touch, self.stable, self.confirmed):
            z.masked_fill_(lift, 0)
        dz = foot[:, 2] - self.origin[:, 2]
        tripod = (loaded == ~moving).all(1)
        self.peak.copy_(torch.where(swing[i] & tripod, torch.maximum(self.peak, dz), self.peak))
        landing = land[i] & (self.stable < 20)
        self.wait += landing.long()
        self.failed |= landing & ((self.wait > 180) | (self.peak < 0.010))
        near = dz.abs() <= 0.005
        self.touch.copy_(torch.where(landing & near & all_down, self.touch + 1, 0))
        gained = landing & ~self.confirmed & (self.touch >= 3)
        self.confirmed |= gained
        self.dx.copy_(torch.where(gained, foot[:, 0] - self.origin[:, 0], self.dx))
        if self.fast:
            self.failed |= gained & ((self.dx * 1000 - self.stride_mm).abs() > 10)
        else:
            self.failed |= gained & ((self.dx < 0.010) | (self.dx > 0.030))
        change = moving & gained[:, None]
        self.segment.copy_(torch.where((begin[:, None] | change)[..., None], feet, self.segment))
        self.anchors[..., :2].copy_(
            torch.where(change[..., None], feet[..., :2], self.anchors[..., :2])
        )
        self.offset.copy_(
            torch.where(
                change[..., None],
                feet[..., :2] - self.sample_geometry(targets, p, i)[..., :2],
                self.offset,
            )
        )
        self.aligned.copy_(torch.where(change, i[:, None], self.aligned))
        self.stable.copy_(
            torch.where(
                landing & self.confirmed, torch.where(all_down, self.stable + 1, 0), self.stable
            )
        )
        done = landing & (self.stable == 20)
        hold |= landing & ~done
        preload = landing & ~self.confirmed & near & (loaded | moving).all(1)
        load = moving * (preload * self.wait).to(x).clamp_max(25)[:, None] * 0.2
        record = torch.stack(
            (
                leg,
                self.lift,
                torch.full_like(i, tick),
                self.dx * 1000,
                self.peak * 1000,
                self.stable,
            ),
            1,
        )
        slot = self.completed.clamp_max(self.events.shape[1] - 1)
        self.events[self.rows, slot] = torch.where(
            done[:, None], record, self.events[self.rows, slot]
        )
        self.completed += done.long()
        unsupported = swing[i] | (land[i] & ~self.confirmed)
        drift = (feet - self.segment).norm(dim=-1)
        drift.masked_fill_((start & hold)[:, None] | (unsupported[:, None] & moving), 0)
        self.drift.copy_(torch.maximum(self.drift, drift))
        if self.dynamic:
            self.past_drift += change * self.segment_peak
            self.segment_peak.copy_(
                torch.where(change, drift, torch.maximum(self.segment_peak, drift))
            )
        self.failed |= (self.drift > 0.010).any(1)
        good = (
            (i == self.last)
            & all_down
            & (x[:, 19:22].norm(dim=1) <= 0.01)
            & (x[:, 22:25].norm(dim=1) <= 0.04)
            & (x[:, 25:].abs().amax(1) <= 0.1)
        )
        self.stop_ticks.copy_(torch.where(good, self.stop_ticks + 1, 0))
        self.stop[:, tick % 50] = x[:, 0] - self.base[:, 0]
        self.stopped.copy_(
            (self.stop_ticks >= 50) & ((self.stop.amax(1) - self.stop.amin(1)) <= 0.001)
        )
        out = self.preview(hold, unsupported, moving)
        self.age += 1
        self.index.add_((~hold).long()).clamp_max_(self.last)
        return (*out, load)

    def preview(self, hold, unsupported, moving):
        body, targets, placed, contacts, *_ = self.table
        p = self.plan[:, None]
        # Centered differences require two extra samples on either side.
        k = (self.index[:, None] + self.window).clamp(0, self.last)
        xyz = self.sample_geometry(body, p, k)
        if self.forward is not None:
            upper = p + (p % 5 < 4).long()
            profile = self.profile[:, None]
            xyz[..., 0] = (
                torch.lerp(
                    self.forward[profile, p, k],
                    self.forward[profile, upper, k],
                    self.stride_slot().frac()[:, None],
                )
                + self.translation[:, None]
            )
        if self.flow:
            # Reserve the last 2 mm of each transfer for the measured recovery.
            slot = self.shift + self.swing + self.land
            phase = (k - 1).clamp_min(0) % self.period
            progress = ((phase % slot + 1).to(xyz) / (slot - 1)).clamp_max(1)
            lag = torch.where(
                (phase < 4 * slot) & (k > 0) & (k <= 2 * self.period), smoothstep(progress), 0.0
            )
            recovery = self.table[-1][self.index]
            lag = torch.where(
                recovery[:, None], (1 - self.wait[:, None].to(xyz) / 20).clamp_min(0), lag
            )
            xyz[..., 0] -= lag * 0.002
        feet = self.sample_geometry(targets, p, k)
        # Blend touchdown correction out over the next swing.
        t = (
            (k[:, :, None] - self.aligned[:, None] - self.period + self.swing).to(xyz) / self.swing
        ).clamp(0, 1)
        feet[..., :2] += (1 - smoothstep(t))[..., None] * self.offset[:, None]
        if self.measured:
            xyz[..., 0] -= self.defer_transfer(k)
            self.correct_swing(feet, t, moving)
        joints = level_ik(self.model, xyz, feet)
        self.failed |= (
            (joints < self.model.lower_limits)
            | (joints > self.model.upper_limits)
            | ~joints.isfinite()
        ).any((1, 2))
        pos = torch.cat((xyz, xyz.new_zeros(self.n, self.h + 5, 3), joints), 2)
        v = (pos[:, 2:] - pos[:, :-2]) / 0.04
        v.masked_fill_(((k[:, 1:-1] == 0) | (k[:, 1:-1] == self.last))[:, :, None], 0)
        a = (v[:, 2:] - v[:, :-2]) / 0.04
        ids = k[:, 2:-2]
        a.masked_fill_(((ids == 0) | (ids == self.last))[:, :, None], 0)
        q = self.model.reference_configuration.expand(self.n, self.h + 1, 19).clone()
        q[:, :, :3] = xyz[:, 2:-2]
        q[:, :, 7:] = joints[:, 2:-2]
        ref = torch.cat((q, v[:, 1:-1]), 2)
        frozen = hold[:, None, None]
        ref = torch.where(frozen, ref[:, :1], ref)
        ref[:, :, 19:].masked_fill_(frozen, 0)
        acc = a[:, :-1].masked_fill(frozen, 0)
        idx = ids[:, :-1]
        mask = contacts[p, idx]
        mask[:, 0] = ~(unsupported[:, None] & moving)
        mask = torch.where(frozen, mask[:, :1], mask)
        gained = mask & (~mask).long().cumsum(1).bool()
        points = torch.where(
            gained[..., None], self.sample_geometry(placed, p, idx), self.anchors[:, None]
        )
        if self.measured:
            points[..., :2] += gained[..., None] * self.correction[:, None]
        return ref, acc, mask, points
