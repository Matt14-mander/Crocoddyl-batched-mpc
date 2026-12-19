"""Chunked derivatives on a fixed Go2 multiple-shooting trajectory."""

from copy import copy

import torch

from .go2_impact import ImpactStage
from .go2_shooting import Go2ShootingDynamics


def pack_flows(flows):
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
    width = len(flows)
    for key in varying:
        data = torch.stack([getattr(f, key) for f in flows], 1)
        setattr(model, key, data.flatten(0, 1))
    if model.reference_configuration.ndim == 2:
        model.reference_configuration = model.reference_configuration.repeat_interleave(width, 0)
    if model.parallel_inertias.ndim == 4:
        model.parallel_inertias = model.parallel_inertias.repeat_interleave(width, 0)
    return model


def event_blocks(p, x, u, times, derivatives=None, graphs=None):
    """Environment-major event pairs. The last reset may target outside the window."""
    stages = [p.dynamics_at(t) for t in times]
    stage = ImpactStage(
        pack_flows([s.flow for s in stages]), pack_flows([s.target for s in stages])
    )

    def pack(data):
        return torch.stack([data[t] for t in times], 1).flatten(0, 1)

    xx = pack(x.unbind(1))
    uu = pack(u.unbind(1))
    if derivatives is None:
        return stage, xx, uu
    rows = tuple(pack(col) for col in zip(*derivatives, strict=True))
    if graphs is not None:
        return graphs.reset(stage, xx, uu, rows)
    return stage.compose_event(xx, uu, rows)


def unpack_events(times, batch, values):
    shaped = [a.unflatten(0, (batch, len(times))) for a in values]
    return {t: tuple(a[:, i] for a in shaped) for i, t in enumerate(times)}


def linearize_nodes(p, x, u, chunk, batch_events=False, graphs=None, *, reuse=False):
    """Return stage tuples in time order, including event rows where applicable."""
    if type(chunk) is not int or chunk < 1:
        raise ValueError("chunk must be a positive integer")
    result = []
    for start in range(0, p.horizon, chunk):
        stop = min(start + chunk, p.horizon)
        stages = [p.dynamics_at(t) for t in range(start, stop)]
        flows = [s.flow if isinstance(s, ImpactStage) else s for s in stages]
        model = pack_flows(flows)
        width = stop - start
        args = (
            x[:, start:stop].flatten(0, 1).contiguous(),
            u[:, start:stop].flatten(0, 1).contiguous(),
        )
        if reuse:
            values = (
                model.linearize(*args, return_pre=True)
                if graphs is None
                else graphs.flow(model, *args, return_pre=True)
            )
        else:
            values = model.linearize(*args) if graphs is None else graphs.flow(model, *args)
        shaped = [a.unflatten(0, (p.batch_size, width)) for a in values]
        for i, stage in enumerate(stages):
            row = tuple(a[:, i] for a in shaped)
            t = start + i
            if not batch_events and isinstance(stage, ImpactStage):
                row = stage.compose_event(x[:, t], u[:, t], row)
            result.append(row)
    if batch_events:
        times = [t for t in range(p.horizon) if isinstance(p.dynamics_at(t), ImpactStage)]
        if times:
            values = event_blocks(p, x, u, times, result, graphs)
            for t, row in unpack_events(times, p.batch_size, values).items():
                result[t] = row
    if reuse:
        return [r[:7] if len(r) == 10 else r[:4] for r in result], {
            t: r[7:] for t, r in enumerate(result) if len(r) == 10
        }
    return result
