"""Compare one native-style step, then restore constraints by scheduled SQP."""

import json
import sys
from dataclasses import replace
from pathlib import Path

import torch

from crocoddyl_batched_mpc.backends.native_step import native_step
from crocoddyl_batched_mpc.models.go2_scheduled_sqp import ScheduledSQP
from examples.go2_n3_compare import ROOT, build

DATA = ROOT / "docs/benchmarks/go2_n31_n4_2026-12-18"


def probes(p, a):
    oracle = json.loads((DATA / "native.json").read_text())["results"]
    output = {}
    for label, rows in oracle.items():
        x = p.x_init.clone()
        if label == "backtrack":
            x[3, 2, 7] += 10.0
        skip = {"hold": 1, "increase": 7}.get(label, 0)
        step = native_step(
            replace(p, x_init=x),
            regularization=1e-9 if label == "base" else 1e-3,
            alphas=tuple(2.0**-i for i in range(skip, 10)),
        )
        errors = {}
        for key in ("alpha", "reg", "dV", "expected", "cost", "stop"):
            y = getattr(step, key)
            ref = y.new_tensor([r[key] for r in rows.values()])
            torch.testing.assert_close(y, ref, atol=1e-9, rtol=1e-9)
            errors[key] = float((y - ref).abs().max())
        assert step.accepted.all()
        if label == "base":
            base = step
            errors["torque"] = float((step.us - a["us1"]).abs().max())
            errors["state"] = float(p.manifold.diff(step.xs, a["xs1"]).abs().max())
            assert max(errors["state"], errors["torque"]) < 1e-8
        output[label] = dict(alpha=step.alpha.tolist(), reg=step.reg.tolist(), errors=errors)
    return output, base


def margins(sqp, forces, u):
    c = sqp.c
    z = forces[..., 2]
    tangent = forces[..., :2]

    def minimum(y):
        return y.masked_fill(~sqp.mask, torch.inf).flatten(1).amin(1).tolist()

    return dict(
        min_normal=minimum(z),
        diamond=minimum(c.friction * z - tangent.abs().sum(-1)),
        circular=minimum(c.friction * z - tangent.norm(dim=-1)),
        swing=forces.masked_fill(sqp.mask[..., None], 0).abs().flatten(1).amax(1).tolist(),
        torque_margin=(c.torque_limits - u.abs()).flatten(1).amin(1).tolist(),
        RR_release_FL_normal=z[3, 1:4, 0].tolist(),
    )


def compare(device):
    p, a, meta = build(device)
    report, step = probes(p, a)
    sqp = ScheduledSQP(p)
    x0 = p.x_init[:, 0]
    result = sqp.solve(x0, step.us)
    gap = sqp.backend._compute_gaps(p, result.xs, result.us).abs().flatten(1).amax(1)
    assert result.feasible.all() and result.qp_converged.all() and gap.max() < 1e-10
    return dict(
        torch=str(torch.__version__),
        device=device,
        native=meta["native_sha256"],
        cases=list(meta["cases"]),
        single_step=report,
        baseline=margins(sqp, a["force"], a["us10"]),
        cost10=a["cost10"].tolist(),
        constrained=margins(sqp, result.forces, result.us),
        cost=result.cost.tolist(),
        accepted_steps=result.accepted_steps.tolist(),
        gap=gap.tolist(),
        feasible=result.feasible.tolist(),
        us=result.us.tolist(),
        xs=result.xs.tolist(),
        forces=result.forces.tolist(),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    Path(sys.argv[2]).write_text(json.dumps(compare(sys.argv[1]), allow_nan=False))
