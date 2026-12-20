"""L3-A3: reproduce first PhysX rejects with complete graph replay, no Isaac import."""

import argparse
import json
from pathlib import Path

import torch

from crocoddyl_batched_mpc.contact_graph import ContactPreviewGraph
from crocoddyl_batched_mpc.models.go2_walk import Go2WalkMPC

INPUTS = "state ref acc masks anchors warm".split()
OUTPUTS = "status usable iterations forces action".split()
FEET = ["FL", "FR", "RL", "RR"]


def freeze(root):
    histories = {
        h: torch.load(root / str(h) / "requests.pt", weights_only=True) for h in (2, 5, 10)
    }
    ticks = set()
    for h, d in histories.items():
        assert d["usable"].shape[1] == 3
        if h == 2:
            assert d["usable"].all()
            continue
        for row in (~d["usable"]).T:
            ticks.add(int(row.nonzero()[0, 0]))
    for h, d in histories.items():
        for t in sorted(ticks):
            if t >= len(d["state"]):
                continue
            snap = {k: v[t].clone() if k in INPUTS + OUTPUTS else v for k, v in d.items()}
            snap["prior_accepted"] = d["usable"][:t].all(0)
            torch.save(snap, root / f"h{h}_t{t}.pt")


def diagnose(graph, mask):
    d = {k: v.cpu() for k, v in graph.solver.diagnostics.items()}
    m = graph.model
    c = graph.constraints
    b, t, _ = d["u"].shape
    actual = graph.forces.cpu().reshape(b, t, 12)
    enabled = mask.repeat_interleave(6, -1)

    def residual(force):
        return force @ c.force_matrix.cpu().T - c.force_bound.cpu() * enabled

    nl = residual(actual)
    local = residual(d["linear_force"])
    qf, qu = d["rows"][:, : 48 * t].split([24 * t, 24 * t], 1)
    qp = torch.maximum(qf.reshape(b, t, 24).amax(2), qu.reshape(b, 2, t, 12).amax((1, 3)))
    if d["rows"].shape[1] > 48 * t:
        qp = torch.maximum(qp, d["rows"][:, 48 * t :].reshape(b, t, 4).amax(2))
    x = d["xs"][:, 1:]
    # Reconstruct the QP's double integrator using the same candidate torques.
    dt = graph.solver.dt
    v0 = d["xs"][:, :1, 19:]
    v = v0 + d["linear_acc"].cumsum(1) * dt
    delta = torch.cat((v.cumsum(1) * dt, v - v0), 2)
    approx = m.manifold.integrate(d["xs"][:, :1].expand_as(x).to(m.device), delta.to(m.device))
    local_z = m.foot_positions(approx.reshape(-1, 37)[:, :19]).reshape(b, t, 4, 3)[..., 2].cpu()
    actual_acc = d["xs"][:, :, 19:].diff(dim=1) / graph.solver.dt
    checks = dict(
        force=nl.amax(2) > 1e-7,
        ground=d["foot"][..., 2].amin(2) < -0.002,
        joint=((x[..., 7:19] < m.lower_limits.cpu()) | (x[..., 7:19] > m.upper_limits.cpu())).any(
            2
        ),
        manifold=~m.manifold.is_valid(x.to(m.device)).cpu(),
        torque=(d["u"].abs() > c.torque_limits.cpu() + 1e-7).any(2),
        swing_force=(actual.reshape(b, t, 4, 3).abs().amax(3).masked_fill(mask, 0) > 1e-9).any(2),
    )
    rows = []
    for i in range(b):
        stages = []
        for j in range(t):
            face = int(nl[i, j].masked_fill(~enabled[i, j], -torch.inf).argmax())
            foot = int(d["foot"][i, j, :, 2].argmin())
            stages.append(
                dict(
                    node=j + 1,
                    contacts=mask[i, j].int().tolist(),
                    qp_excess=float(qp[i, j].clamp_min(0)),
                    qp_force_excess=float(qf.view(b, t, 24)[i, j].amax().clamp_min(0)),
                    qp_torque_excess=float(qu.reshape(b, 2, t, 12)[i, :, j].amax().clamp_min(0)),
                    qp_height_excess=float(
                        d["rows"][i, 48 * t :].reshape(t, 4)[j].amax().clamp_min(0)
                    )
                    if d["rows"].shape[1] > 48 * t
                    else None,
                    failures=[k for k, v in checks.items() if v[i, j]],
                    worst_face=[FEET[face // 6], face % 6],
                    local_N=float(local[i, j, face]),
                    nonlinear_N=float(nl[i, j, face]),
                    lowest_foot=FEET[foot],
                    local_z_mm=(local_z[i, j] * 1000).tolist(),
                    nonlinear_z_mm=(d["foot"][i, j, :, 2] * 1000).tolist(),
                    local_same_foot_z_mm=float(local_z[i, j, foot] * 1000),
                    local_min_z_mm=float(local_z[i, j].min() * 1000),
                    min_z_mm=float(d["foot"][i, j, foot, 2] * 1000),
                    force_delta_max_N=float((actual[i, j] - d["linear_force"][i, j]).abs().max()),
                    base_acc_delta_max_mps2=float(
                        (actual_acc[i, j, :3] - d["linear_acc"][i, j, :3]).abs().max()
                    ),
                )
            )
        rows.append(
            dict(
                valid=bool(d["valid"][i]),
                qp_ok=bool(d["qp_ok"][i]),
                converged=bool(d["converged"][i]),
                primal=float(d["violation"][i]),
                dual=float(d["dual"][i]),
                finite_cost=bool(d["cost"][i].isfinite()),
                first_qp=next((s["node"] for s in stages if s["qp_excess"] > 1e-7), None),
                first_nonlinear=next((s["node"] for s in stages if s["failures"]), None),
                stages=stages,
            )
        )
    return rows


def replay(root):
    graphs = {}
    results = {}
    for path in sorted(root.glob("h*_t*.pt")):
        d = torch.load(path, weights_only=True)
        if not d["prior_accepted"].any():
            continue
        h = d["warm"].shape[1]
        for n in sorted({2, h}):
            if n not in graphs:
                tracker = Go2WalkMPC(
                    3,
                    device="cuda:0",
                    dt=d["dt"],
                    force_margin=d["margin"],
                    qp_iterations=d["budget"],
                    compile_physics=d["compiled"],
                )
                graph = ContactPreviewGraph(tracker, n)
                graph.solver.diagnostics = {}
                graphs[n] = graph
            graph = graphs[n]
            for key in (
                "state_weight",
                "acceleration_weight",
                "force_matrix",
                "force_bound",
                "torque_limits",
            ):
                obj = graph.tracker if hasattr(graph.tracker, key) else graph.constraints
                assert torch.equal(getattr(obj, key).cpu(), d[key])
            mask = d["masks"][:, :n]
            args = [
                v.cuda().contiguous()
                for v in (
                    d["state"],
                    d["ref"][:, : n + 1],
                    d["acc"][:, :n],
                    mask,
                    d["anchors"][:, :n],
                )
            ]
            if not hasattr(graph, "graph"):
                graph.compute(*args)
            for start in ("warm", "cold"):
                graph.reset()
                if start == "warm":
                    graph.warm.copy_(d["warm"][:, :n])
                action, r = graph.compute(*args)
                if n == h and start == "warm":
                    for key, v in zip(
                        OUTPUTS, (r.status, r.usable, r.iterations, graph.forces, action)
                    ):
                        torch.testing.assert_close(v.cpu(), d[key], rtol=0, atol=0)
                rows = diagnose(graph, mask)
                for i, row in enumerate(rows):
                    row.update(
                        status=int(r.status[i]),
                        usable=bool(r.usable[i]),
                        iterations=int(r.iterations[i]),
                        warm_max_nm=float(d["warm"][i, :n].abs().max()) if start == "warm" else 0.0,
                    )
                    assert row["usable"] == (
                        row["valid"]
                        and row["qp_ok"]
                        and row["finite_cost"]
                        and row["first_nonlinear"] is None
                    )
                key = f"{path.stem}_{n}_{start}"
                results[key] = rows
                a = rows[2]
                print(
                    key,
                    a["warm_max_nm"],
                    a["status"],
                    a["primal"],
                    a["first_qp"],
                    a["first_nonlinear"],
                    a["stages"][(a["first_nonlinear"] or n) - 1],
                    flush=True,
                )
    assert set(graphs) == {2, 5, 10}
    (root / "diagnosis.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        freeze(args.root)
    replay(args.root)
