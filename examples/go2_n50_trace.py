"""Exclusive current-stream intervals and host spans, in a dedicated replay only."""

from contextlib import ExitStack
from functools import wraps
from time import perf_counter_ns
from unittest.mock import patch

import torch

from crocoddyl_batched_mpc.backends.torch_ddp import TorchDDPBackend
from crocoddyl_batched_mpc.models import go2_impact as impact
from crocoddyl_batched_mpc.models import go2_recovery as recovery
from crocoddyl_batched_mpc.models import go2_rolling as rolling
from crocoddyl_batched_mpc.models.go2_scheduled_sqp import ScheduledSQP
from crocoddyl_batched_mpc.models.go2_shooting import Go2ShootingDynamics

R = recovery.RecoverySQP
M = rolling.RollingMPC
SCOPES = [
    (M, "propose", "propose"),
    (M, "apply", "apply"),
    (rolling, "window", "window"),
    (rolling, "rolling_solver", "setup"),
    (M, "guesses", "warm_start"),
    (rolling, "native_step", "fddp"),
    (TorchDDPBackend, "_backward_pass", "backward"),
    (TorchDDPBackend, "_rollout", "rollout"),
    (R, "solve", "sqp"),
    (R, "_direction", "direction"),
    (ScheduledSQP, "_subproblem", "condense"),
    (R, "_trial", "trial"),
    (R, "_metrics", "constraints"),
    (recovery, "solve_inequality_qp", "qp"),
    (Go2ShootingDynamics, "linearize", "flow_jacobian"),
    (Go2ShootingDynamics, "_local_jacobians", "local_jvp"),
    (torch.linalg, "lu_factor_ex", "lu_factor"),
    (torch.linalg, "lu_solve", "lu_solve"),
    (torch.linalg, "solve_ex", "direct_solve"),
    (impact, "plastic_impact", "reset"),
    (recovery, "plastic_impact", "reset"),
]


def aggregate(samples):
    """Each direct child contributes once to its parent's inclusive time."""
    table = {}
    for i, s in enumerate(samples):
        path = s["path"]
        row = table.setdefault(path, dict(calls=0, stream_ms=0.0, host_ms=0.0, total_stream_ms=0.0))
        row["calls"] += 1
        row["stream_ms"] += s["gpu"]
        row["host_ms"] += s["cpu"]
        row["total_stream_ms"] += s["gpu"]
        parent = s["parent"]
        if parent is not None:
            if not 0 <= parent < i:
                raise ValueError("invalid parent")
            table[samples[parent]["path"]]["stream_ms"] -= s["gpu"]
            table[samples[parent]["path"]]["host_ms"] -= s["cpu"]
    return table


class StageTrace(ExitStack):
    """Process-local wrappers. No per-region device synchronization."""

    def __init__(self):
        super().__init__()
        self.spans = []
        self.parents = []

    def wrap(self, original, label):
        @wraps(original)
        def wrapped(*args, **kwargs):
            name = label
            if name == "local_jvp":
                name = "speed_jvp" if args[1].__name__ == "speed" else "kkt_jvp"
            if name == "reset" and kwargs.get("derivatives"):
                name = "reset_jacobian"
            parent = self.parents[-1] if self.parents else None
            path = name if parent is None else self.spans[parent]["path"] + "/" + name
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            span = dict(parent=parent, path=path, begin=begin, end=end)
            self.parents.append(len(self.spans))
            self.spans.append(span)
            begin.record()
            start = perf_counter_ns()
            try:
                return original(*args, **kwargs)
            finally:
                span["cpu"] = (perf_counter_ns() - start) / 1e6
                end.record()
                self.parents.pop()

        return wrapped

    def __enter__(self):
        super().__enter__()
        try:
            for obj, key, label in SCOPES:
                self.enter_context(patch.object(obj, key, self.wrap(getattr(obj, key), label)))
        except BaseException:
            self.close()
            raise
        return self

    def results(self):
        for s in self.spans:
            s["gpu"] = s["begin"].elapsed_time(s["end"])
        return aggregate(self.spans)
