"""Velocity-conditioned forward footholds for protected single-swing exploration."""

from itertools import permutations

import torch

from .crawl_tensor import TensorCrawl, forward_profiles, templates
from .goal_tracking import straight_stride


def footholds(xy, goal, previous, action, *, guard=True):
    mm, finish = straight_stride(xy, goal, previous, rapid=True)
    # Bounded longitudinal speed residual. The final cycle closes the measured distance.
    mm = torch.where(finish, mm, (mm + action[:, 0] * 8).clamp(20, 100))
    order = action[:, 6:].argsort(dim=1, stable=True)
    if guard:
        # Compare the two admissible orders by their rank-weighted contact scores.
        scores = action[:, 6:]
        mirror = scores[:, 1] + 3 * scores[:, 3] < scores[:, 0] + 3 * scores[:, 2]
        order = order.new_tensor([2, 0, 3, 1]) ^ mirror.long()[:, None]
    return mm, finish, order


class Horizontal(TensorCrawl):
    def __init__(self, model, n, threshold):
        super().__init__(
            model,
            n,
            threshold,
            5,
            continuous=True,
            cycles=22,
            fast=True,
            profiles=[2] * n,
            rapid=True,
            flow=True,
        )
        self.orders = torch.tensor(list(permutations(range(4))), device=model.device)
        strides = torch.linspace(0.02, 0.1, 5, dtype=self.base.dtype, device=model.device).repeat(
            24
        )
        self.table = templates(
            model,
            strides,
            None,
            shift_ticks=14,
            swing_ticks=15,
            land_ticks=1,
            support=0.46,
            order=self.orders.repeat_interleave(5, 0),
        )
        self.forward = forward_profiles(
            self.table[0], self.period, self.shift, self.swing, self.land
        )
        self.choice = torch.zeros_like(self.rows)
        self.twist = self.base.new_zeros(n, 6)
        self.buffers.update(choice=self.choice, twist=self.twist)

    def _advance_cycle(self):
        edge = (
            (self.index == 1)
            | (self.index == self.period + 1)
            | ((self.index == 2 * self.period + 1) & (self.cycle + 1 < self.limit))
        )
        super()._advance_cycle()
        self.plan.copy_(torch.where(edge, 5 * self.choice + self.stride_slot().long(), self.plan))
        # Recompute the next swing time of each foot when its slot changes.
        slot = self.orders[self.choice].argsort(1)
        aligned = self.index[:, None] - 1 + 30 * (slot + 1) - self.period
        self.aligned.copy_(torch.where(edge[:, None], aligned, self.aligned))

    def preview(self, *args):
        ref, acc, mask, points = super().preview(*args)
        ref[:, :, 19:25] += self.twist[:, None] * (self.index < self.last)[:, None, None]
        return ref, acc, mask, points
