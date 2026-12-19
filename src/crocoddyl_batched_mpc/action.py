"""Model-independent discrete running actions for batched shooting."""

from dataclasses import dataclass

from torch import Tensor

from .costs import CostModel
from .dynamics import DynamicsModel


@dataclass(frozen=True)
class BatchedActionModel:
    """A running action. The final knot is a separate state-only cost.

    calc returns (next state, stage cost). calc_diff returns dynamics and
    cost blocks in the same tangent chart as the shooting problem.
    """

    dynamics: DynamicsModel
    cost: CostModel

    def __post_init__(self):
        d, c = self.dynamics, self.cost
        if (d.nx, getattr(d, "ndx", d.nx), d.nu) != (c.nx, getattr(c, "ndx", c.nx), c.nu):
            raise ValueError("running action dimensions disagree")

    def calc(self, x: Tensor, u: Tensor):
        return self.dynamics.calc(x, u), self.cost.calc(x, u)

    def calc_diff(self, x: Tensor, u: Tensor):
        return self.dynamics.calc_diff(x, u), self.cost.calc_diff(x, u)
