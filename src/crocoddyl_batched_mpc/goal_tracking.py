"""Planar goal commands and fixed-order straight crawl baseline (SI units)."""

import torch

PERIOD_S = 8.2
MAX_SPEED = 0.080 / PERIOD_S


def sample_goals(xy, radius=5.0, generator=None):
    if radius <= 0:
        raise ValueError("positive radius required")
    u = torch.rand(xy.shape, device=xy.device, dtype=xy.dtype, generator=generator)
    theta = u[:, 0] * (2 * torch.pi)
    return xy + radius * u[:, 1:].sqrt() * torch.stack((theta.cos(), theta.sin()), 1)


def velocity_command(xy, goal, vmax=MAX_SPEED, gain=0.55 / PERIOD_S):
    """World-frame planar ramp, clipped by speed norm."""
    v = (goal - xy) * gain
    return v * (vmax / v.norm(dim=1, keepdim=True).clamp_min(1e-12)).clamp_max(1)


def straight_stride(xy, goal, previous_mm):
    """Rate limit at start, shrink with distance and close the final step."""
    remaining = (goal[:, 0] - xy[:, 0]) * 1000
    v = velocity_command(xy, goal)[:, 0]
    cap = torch.where(previous_mm == 0, 40.0, previous_mm + 20)
    final = remaining <= 50
    stride = torch.where(final, remaining, torch.minimum(v * PERIOD_S * 1000, cap))
    return stride.clamp(20, 80), final
