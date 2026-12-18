"""Go2 contact trajectory v1. No solver or simulation dependencies."""

import math
from dataclasses import dataclass
from typing import ClassVar

import torch
from torch import Tensor


@dataclass(frozen=True)
class Go2ContactProblem:
    """Borrowed tensors in environment-local world coordinates, SI units.

    State = xyz, xyzw, 12 joints, body linear/angular velocity, 12 rates.
    Legs FL/FR/RL/RR, each hip/thigh/calf. True means stance on [k,k+1).
    The terminal state has no outgoing controls, contacts or accelerations.
    The caller retains ownership and must not mutate tensors during solve.
    """

    version: ClassVar[int] = 1
    reference: Tensor  # [B,T+1,37]
    acceleration: Tensor  # [B,T,18]
    contact_mask: Tensor  # [B,T,4]
    anchors: Tensor  # [B,T,4,3]
    dt: float

    def validate(self, x0: Tensor) -> None:
        """Check metadata only. Numerical feasibility is evaluated independently per row."""
        if not math.isfinite(self.dt) or self.dt <= 0:
            raise ValueError("dt must be finite and positive")
        if x0.ndim != 2 or not x0.shape[0] or x0.shape[1] != 37 or not x0.is_floating_point():
            raise ValueError("expected floating x0[B,37]")
        if self.contact_mask.ndim != 3 or not self.contact_mask.shape[1]:
            raise ValueError("expected nonempty contact_mask[B,T,4]")
        b, t = self.contact_mask.shape[:2]
        if b != x0.shape[0]:
            raise ValueError("contact_mask batch must match x0")
        for name, shape, dtype in (
            ("reference", (b, t + 1, 37), x0.dtype),
            ("acceleration", (b, t, 18), x0.dtype),
            ("contact_mask", (b, t, 4), torch.bool),
            ("anchors", (b, t, 4, 3), x0.dtype),
        ):
            value = getattr(self, name)
            if value.shape != shape or value.dtype != dtype or value.device != x0.device:
                raise ValueError(f"expected {name}{shape} with {dtype} on {x0.device}")
