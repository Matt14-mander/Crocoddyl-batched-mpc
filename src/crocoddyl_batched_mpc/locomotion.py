"""Flat-ground twist and independent flight requests, FL/FR/RL/RR order."""

import torch

from .lie import quaternion_exp, quaternion_matrix, quaternion_multiply


class FlightPlan:
    """Submit once per decision and shift once per MPC tick. Negative chi injects."""

    def __init__(
        self,
        count,
        device,
        *,
        nodes=40,
        injection=4,
        duration=30,
        bounds=(0.06, 0.04, 0.02, 0.12, 0.12, 0.25),
    ):
        if not (count > 0 and 0 <= injection and 0 < duration <= nodes - injection):
            raise ValueError("invalid flight horizon")
        self.phase = torch.zeros(count, nodes, 4, device=device, dtype=torch.long)
        self.twist = torch.zeros(count, 6, device=device, dtype=torch.float64)
        self.bounds = self.twist.new_tensor(bounds)
        if self.bounds.shape != (6,) or not (torch.isfinite(self.bounds) & (self.bounds > 0)).all():
            raise ValueError("invalid twist bounds")
        self.start = injection
        self.length = duration
        self.ramp = torch.arange(1, duration + 1, device=device)[:, None]

    def reset(self, ids):
        self.phase[ids] = 0
        self.twist[ids] = 0

    def submit(self, action):
        if action.shape != (len(self.phase), 10) or not torch.isfinite(action).all():
            raise ValueError("expected finite [B,10]")
        action = action.detach().clamp(-1, 1)
        self.twist.copy_(action[:, :6] * self.bounds)
        block = self.phase[:, self.start : self.start + self.length]
        accepted = (action[:, 6:] < 0) & ~block.any(dim=1)
        block.copy_(torch.where(accepted[:, None], self.ramp, block))
        return accepted

    def advance(self):
        self.phase = torch.roll(self.phase, -1, 1)
        self.phase[:, -1] = 0

    def observation(self):
        active = self.phase > 0
        return torch.cat(
            (
                active.to(torch.float32).argmax(1).float() / self.phase.shape[1],
                active.sum(1).float() / self.length,
            ),
            dim=1,
        )


def flight_library(model, length, dt, height=0.02):
    """Precompute vertical lift/land joint targets for the local tracking backend."""
    from .models.go2_walk import go2_leg_ik

    q = model.reference_configuration
    h = torch.arange(length + 1, device=q.device, dtype=q.dtype) / length
    feet = model.contact_positions.expand(length + 1, 4, 3).clone()
    feet[:, :, 2] += height * (16 * h.square() * (1 - h).square())[:, None]
    pos = go2_leg_ik(model, q.expand(length + 1, -1), feet)[:, 7:].reshape(-1, 4, 3)
    vel = torch.zeros_like(pos)
    vel[1:-1] = (pos[2:] - pos[:-2]) / (2 * dt)
    acc = torch.zeros_like(pos)
    acc[1:-1] = (vel[2:] - vel[:-2]) / (2 * dt)
    return torch.cat((pos, vel, acc), -1)


def tracking_reference(plan, model, state, library, horizon, dt):
    if horizon >= plan.phase.shape[1]:
        raise ValueError("contact preview too short")
    phase = plan.phase[:, : horizon + 1]
    leg = torch.arange(4, device=state.device)
    q, v, a = library[phase, leg].chunk(3, -1)
    ref = model.standing_state.expand(len(state), horizon + 1, -1).clone()
    t = torch.arange(horizon + 1, device=state.device, dtype=state.dtype)[None, :, None] * dt
    rot = state[:, None, 3:7]
    twist = plan.twist[:, None]
    ref[:, :, :2] = state[:, None, :2]
    ref[:, :, :3] += t * (quaternion_matrix(rot) @ twist[:, :, :3, None]).squeeze(-1)
    ref[:, :, 3:7] = quaternion_multiply(rot, quaternion_exp(t * twist[:, :, 3:]))
    ref[:, :, 7:19] = q.flatten(2)
    ref[:, :, 19:25] = twist
    ref[:, :, 25:] = v.flatten(2)
    acc = state.new_zeros(len(state), 18)
    acc[:, 6:] = a[:, 0].flatten(1)
    return ref, acc, phase[:, 0] == 0


def transfer_library(model, plan, dt, recovery=12, center=35):
    """Single-foot CoM preparation and return profiles in the nominal stance."""
    from .models.go2_walk import go2_center_of_mass, go2_leg_ik, smoothstep

    q0 = model.reference_configuration
    feet = model.contact_positions
    base = q0.expand(4, -1).clone()
    mid = (feet[[1, 0, 3, 2], :2] + feet[[2, 3, 0, 1], :2]) / 2
    desired = torch.lerp(mid, (feet[:, :2].sum(0) - feet[:, :2]) / 3, 0.35)
    for _ in range(4):
        pose = go2_leg_ik(model, base, feet.expand(4, -1, -1))
        base[:, :2] += desired - go2_center_of_mass(model, pose)[:, :2]
    length = plan.start + plan.length + recovery + center
    k = torch.arange(length + 1, device=q0.device, dtype=q0.dtype)
    amp = smoothstep((k / plan.start).clamp_max(1)) * smoothstep(
        ((length - k) / center).clamp_max(1)
    )
    body = q0 + (base[:, None] - q0) * amp[:, None]
    u = ((k - plan.start) / plan.length).clamp(0, 1)
    targets = feet.expand(4, len(k), 4, 3).clone()
    targets[:, :, :, 2] += (
        0.02 * 64 * (u * (1 - u))[None, :, None] ** 3 * torch.eye(4, device=k.device)[:, None]
    )
    q = go2_leg_ik(model, body.reshape(-1, 19), targets.reshape(-1, 4, 3)).view(4, -1, 19)
    v = q.new_zeros(4, len(k), 18)
    v[:, 1:-1, :3] = (q[:, 2:, :3] - q[:, :-2, :3]) / (2 * dt)
    v[:, 1:-1, 6:] = (q[:, 2:, 7:] - q[:, :-2, 7:]) / (2 * dt)
    acc = torch.zeros_like(v)
    acc[:, 1:-1] = (v[:, 2:] - v[:, :-2]) / (2 * dt)
    return torch.cat((q - q0, v, acc), -1)[:, 1:]
