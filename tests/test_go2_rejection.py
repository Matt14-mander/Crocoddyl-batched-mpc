"""Offline regression on the first A2-4 rejection in each long horizon."""

from pathlib import Path

import pytest
import torch

from crocoddyl_batched_mpc.contact_preview import ContactPreviewMPC
from crocoddyl_batched_mpc.models.go2_walk import Go2WalkMPC


@pytest.mark.parametrize("h,tick", [(5, 50), (10, 39)])
def test_first_rejection(h, tick):
    root = Path(__file__).resolve().parents[1] / "docs/benchmarks/go2_l3a3_2026-12-20"
    d = torch.load(root / f"h{h}_t{tick}.pt", weights_only=True)
    assert d["prior_accepted"].all() and not d["usable"].any()
    base = Go2WalkMPC(3, compile_physics=False, qp_iterations=d["budget"])
    for n in (2, h):
        solver = ContactPreviewMPC(base, n, batch_checks=True)
        solver.diagnostics = {}
        for warm in (True, False):
            solver.reset()
            if warm:
                solver.warm.copy_(d["warm"][:, :n])
            _, out = solver.compute(
                d["state"],
                d["ref"][:, : n + 1],
                d["acc"][:, :n],
                d["masks"][:, :n],
                d["anchors"][:, :n],
            )
            trace = solver.diagnostics
            assert trace["valid"].all() and trace["qp_ok"].all()
            assert (out.usable == (n == 2)).all()
            z = trace["foot"][..., 2]
            assert (z[:, :-1] >= -0.002).all()
            if n == h:
                assert (z[:, -1, 2] < -0.002).all()
                assert (z[:, -1, [0, 1, 3]] >= -0.002).all()
                assert (out.status == 3).all() and not solver.warm.any()
                v = d["state"][:, None, 19:] + trace["linear_acc"].cumsum(1) * base.dt
                delta = torch.cat((v.sum(1) * base.dt, v[:, -1] - d["state"][:, 19:]), 1)
                x = base.model.manifold.integrate(d["state"], delta)
                assert ((base.model.foot_positions(x[:, :19])[:, 2, 2] < -0.002) == (h == 5)).all()
