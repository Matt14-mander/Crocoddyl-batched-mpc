"""Planar waypoint task, independent of the contact/action decoder."""

import math
from dataclasses import dataclass

import torch

from .goal_tracking import sample_goals, velocity_command


@dataclass(frozen=True)
class PlanarTask:
    radius: float = 5.0
    vmax: float = 1.0
    gain: float = 1.0

    def __post_init__(self):
        if not all(math.isfinite(v) and v > 0 for v in (self.radius, self.vmax, self.gain)):
            raise ValueError("positive finite radius, vmax and gain required")

    def sample(self, xy):
        return sample_goals(xy, self.radius)

    def command(self, xy, target):
        return torch.cat((target - xy, velocity_command(xy, target, self.vmax, self.gain)), 1)

    def terms(self, velocity, desired, action, previous, power):
        tracking = torch.exp(-(velocity - desired).norm(dim=1) / self.vmax)
        rate = (action - previous).square().mean(1)
        cot = power.relu() / (15 * 9.81 * desired.norm(dim=1) + 0.1)
        return torch.stack((tracking, -0.1 * rate, -0.1 * cot), 1)
