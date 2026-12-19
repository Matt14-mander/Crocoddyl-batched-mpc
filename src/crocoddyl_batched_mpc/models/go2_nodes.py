"""Chunked derivatives on a fixed Go2 multiple-shooting trajectory."""

from copy import copy

import torch

from .go2_impact import ImpactStage
from .go2_shooting import Go2ShootingDynamics


def linearize_nodes(p, x, u, chunk):
    """Return stage tuples in time order, including event rows where applicable."""
    if type(chunk) is not int or chunk < 1:
        raise ValueError("chunk must be a positive integer")
    result = []
    for start in range(0, p.horizon, chunk):
        stop = min(start + chunk, p.horizon)
        stages = [p.dynamics_at(t) for t in range(start, stop)]
        flows = [s.flow if isinstance(s, ImpactStage) else s for s in stages]
        model = copy(flows[0])
        # go2_shooting_problem uses shallow copies. Fail closed if a stage
        # overrides shared geometry, integration, stabilization or payload.
        varying = {"contact_mask", "contact_positions"}
        for f in flows:
            if (
                type(f) is not Go2ShootingDynamics
                or vars(f).keys() != vars(model).keys()
                or any(v is not getattr(model, k) for k, v in vars(f).items() if k not in varying)
            ):
                raise ValueError("expected Go2 stages with shared flow parameters")
        width = stop - start
        for key in varying:
            data = torch.stack([getattr(f, key) for f in flows], 1)
            setattr(model, key, data.flatten(0, 1))
        if model.reference_configuration.ndim == 2:
            model.reference_configuration = model.reference_configuration.repeat_interleave(
                width, 0
            )
        if model.parallel_inertias.ndim == 4:
            model.parallel_inertias = model.parallel_inertias.repeat_interleave(width, 0)
        values = model.linearize(
            x[:, start:stop].flatten(0, 1).contiguous(),
            u[:, start:stop].flatten(0, 1).contiguous(),
        )
        shaped = [a.unflatten(0, (p.batch_size, width)) for a in values]
        for i, stage in enumerate(stages):
            row = tuple(a[:, i] for a in shaped)
            t = start + i
            if isinstance(stage, ImpactStage):
                row = stage.compose_event(x[:, t], u[:, t], row)
            result.append(row)
    return result
