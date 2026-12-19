"""Profile unblocked and microbatched LU and check changing CUDA graph inputs."""

import sys
from copy import copy
from pathlib import Path
from statistics import median

import torch

from crocoddyl_batched_mpc.models.go2_graph import ContactGraph
from crocoddyl_batched_mpc.models.go2_impact import ImpactStage, plastic_impact
from crocoddyl_batched_mpc.models.go2_nodes import pack_flows
from examples.go2_n53_audit import checkpoint, save
from examples.go2_n54 import sample, timed


def inputs(plan, t, width, impact):
    s = plan.dynamics_at(t)
    f = s.flow if isinstance(s, ImpactStage) else s
    incoming = [
        plan.x_init[:, t].repeat_interleave(width, 0),
        plan.u_init[:, t].repeat_interleave(width, 0),
        f.parallel_inertias.repeat_interleave(width, 0),
        f.contact_mask.repeat_interleave(width, 0),
        f.contact_positions.repeat_interleave(width, 0),
    ]
    if impact:
        target = s.target if isinstance(s, ImpactStage) else f
        incoming.extend(
            [
                target.contact_mask.repeat_interleave(width, 0),
                target.contact_positions.repeat_interleave(width, 0),
            ]
        )
    return tuple(incoming)


def eager(model, values, chunk=None):
    flow = copy(model)
    x, u, flow.parallel_inertias, flow.contact_mask, flow.contact_positions, *extra = values
    r = flow.contact_dynamics(x, u, solve_chunk=chunk)
    pre = flow.integrate_acceleration(x, r.acceleration)
    if not extra:
        return pre, r.forces_world
    target = copy(flow)
    target.contact_mask, target.contact_positions = extra
    post, imp, speed = plastic_impact(target, pre, return_speed=True, solve_chunk=chunk)
    active = (target.contact_mask & ~flow.contact_mask).any(-1)
    return (
        torch.where(active[:, None], post, pre),
        r.forces_world,
        torch.where(active[:, None, None], imp, 0.0),
        speed,
    )


def cases(plan, width, impact):
    base = inputs(plan, 3, width, impact)
    yield "initial", base
    for i, key in enumerate(("state", "torque", "payload")):
        v = list(base)
        v[i] = v[i].clone()
        if i == 0:
            v[i][:, 19:] += 0.003
        elif i == 1:
            v[i] += torch.arange(len(v[i]), device=v[i].device)[:, None] * 0.01 + 0.02
        else:
            v[i][:, 0, :3, :3] += 0.75 * torch.eye(3, device=v[i].device, dtype=v[i].dtype)
        yield key, tuple(v)
    for t in (8, 13, 6, 18, 3):
        yield f"phase_{t}", inputs(plan, t, width, impact)


def run_case(folder, plan, width, impact):
    model = pack_flows([plan.dynamics_at(0)] * width)
    data = list(cases(plan, width, impact))
    tag = f"n{model.parameter_batch_size}_{int(impact)}"
    v = data[0][1]
    build, graph = timed(lambda: ContactGraph(model, *v[:2], impact=impact))
    errors = {}
    times = [[], [], []]
    first = None
    for i, (key, values) in enumerate(data):
        funcs = (
            lambda: eager(model, values),
            lambda: eager(model, values, 12),
            lambda: graph(*values),
        )
        outputs = {}
        for j in ((0, 1, 2), (2, 0, 1), (1, 2, 0))[i % 3]:
            ms, outputs[j] = timed(funcs[j])
            times[j].append(ms)
        if first is None:
            first = outputs[2]
            baseline = outputs[0]
        for j in (1, 2):
            torch.testing.assert_close(outputs[0], outputs[j], rtol=1e-9, atol=1e-9)
        errors[key] = dict(
            graph=[float((a - b).abs().max()) for a, b in zip(outputs[0], outputs[2], strict=True)],
            change=float((outputs[2][0] - first[0]).abs().max()),
        )
        if key in ("state", "torque", "payload"):
            assert errors[key]["change"] > 1e-10
    torch.testing.assert_close(first, baseline, rtol=1e-9, atol=1e-9)
    med = list(map(median, times))
    save(
        folder,
        tag,
        dict(
            capture_ms=build, errors=errors, times_ms=times, median_ms=med, speedup=med[0] / med[2]
        ),
    )
    if width == 6 and impact:
        sample(folder, "full", lambda: eager(model, v))
        sample(folder, "split", lambda: eager(model, v, 12))
        sample(folder, "replay", lambda: graph(*v))


def run(folder):
    torch.set_num_threads(1)
    c, *_ = checkpoint(folder)
    out = folder / "graph54"
    out.mkdir(exist_ok=True)
    for width in (1, 6):
        for impact in (False, True):
            run_case(out, c.plan, width, impact)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
