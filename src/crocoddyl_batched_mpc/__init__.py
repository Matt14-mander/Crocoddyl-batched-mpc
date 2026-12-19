"""Tensor-first batched MPC with validated LQR and an experimental nonlinear DDP backend."""

from .action import BatchedActionModel
from .controller import MPCController
from .ddp_problem import DDPProblem
from .dynamics import AutoDiffDynamics, DynamicsModel
from .problem import LQRProblem
from .result import MPCResult, SolveStatus
from .solver import BatchedMPC

__version__ = "0.1.0"
__all__ = [
    "BatchedActionModel",
    "AutoDiffDynamics",
    "DynamicsModel",
    "BatchedMPC",
    "DDPProblem",
    "LQRProblem",
    "MPCController",
    "MPCResult",
    "SolveStatus",
]
