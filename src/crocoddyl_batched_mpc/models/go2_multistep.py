"""Short-horizon, prescribed Go2 walk and diagonal trot stress cases."""

from itertools import product

import torch

from .go2_shooting import Go2ShootingDynamics, go2_shooting_problem
from .go2_walk import go2_leg_ik

GAITS = {"walk": ((3,), (1,), (2,), (0,)), "trot": ((0, 3), (1, 2))}
GRID = tuple(product(GAITS, (0.2, 0.4, 0.6), (0.0, 1.0, 5.0), (0.0, 1.5, 3.0)))


def build_multistep(horizon, scenarios=GRID, device="cpu"):
    """Each row specifies gait, surface friction, minimum stance load and payload kg."""
    if not scenarios or horizon < 10 or horizon % 5:
        raise ValueError("expected nonempty batch and complete five-stage phases")
    model = Go2ShootingDynamics(device=device, dt=0.02)
    q0 = model.reference_configuration
    b = len(scenarios)
    params = q0.new_tensor([s[1:] for s in scenarios])
    if not torch.isfinite(params).all() or (params[:, 2] < 0).any():
        raise ValueError("invalid payload or contact parameters")
    # Build just two IK trajectories regardless of the number of parameter combinations.
    paths = []
    for groups in GAITS.values():
        pos = model.contact_positions.clone()
        feet = pos.repeat(horizon + 1, 1, 1)
        anchors = feet[:-1].clone()
        mask = torch.ones(horizon, 4, dtype=torch.bool, device=device)
        for phase in range(horizon // 5):
            t = phase * 5
            legs = list(groups[phase % len(groups)])
            mask[t : t + 4, legs] = False
            anchors[t : t + 4] = pos
            for k in range(4):
                s = k / 4
                feet[t + k] = pos
                feet[t + k, legs, 0] += 0.008 * s * s * (3 - 2 * s)
                feet[t + k, legs, 2] += 0.008 * 16 * s * s * (1 - s) ** 2
            pos[legs, 0] += 0.008
            anchors[t + 4] = pos
            feet[t + 4 : t + 6] = pos
        bases = q0.repeat(horizon + 1, 1)
        bases[:, 0] += (feet[:, :, 0] - feet[0, :, 0]).mean(1)
        q = go2_leg_ik(model, bases, feet)
        v = q.new_zeros(horizon + 1, 18)
        v[1:, :3] = (q[1:, :3] - q[:-1, :3]) / model.dt
        v[1:, 6:] = (q[1:, 7:] - q[:-1, 7:]) / model.dt
        paths.append((torch.cat((q, v), 1), mask, anchors))
    ids = torch.tensor([list(GAITS).index(row[0]) for row in scenarios], device=device)
    x, mask, anchors = (torch.stack(col)[ids] for col in zip(*paths))

    # Spatial convention [linear, angular]. Point mass exactly at the trunk origin.
    model.parallel_inertias = model.parallel_inertias.expand(b, -1, -1, -1).clone()
    model.parallel_inertias[:, 0, :3, :3] += params[:, 2, None, None] * model.eye3
    model.reference_configuration = q0.expand(b, -1)
    controls = []
    for t in range(horizon):
        M, h, J, _, _ = model._contact_system(x[:, t], mask[:, t], anchors[:, t])
        acc = (x[:, t + 1, 19:] - x[:, t, 19:]) / model.dt
        wrench = h + (M @ acc.unsqueeze(-1)).squeeze(-1)
        # Least-squares base wrench balance is a seed only, including rank-deficient pairs.
        force = torch.linalg.pinv(J[:, :, :6].mT, rtol=1e-9) @ wrench[:, :6, None]
        controls.append(wrench[:, 6:] - (J[:, :, 6:].mT @ force).squeeze(-1))
    u = torch.stack(controls, 1)
    Q = torch.diag(
        q0.new_tensor([500.0, 500.0, 1500.0] + [300.0] * 3 + [100.0] * 12 + [10.0] * 6 + [1.0] * 12)
    )
    R = 0.01 * torch.eye(12, device=device, dtype=q0.dtype)
    p = go2_shooting_problem(
        model,
        mask,
        anchors,
        x,
        u,
        Q,
        R,
        10 * Q,
        x_init=x,
        u_init=u,
        regularization_init=1e-9,
        cost_tolerance=1e-12,
    )
    return p, params[:, :2]
