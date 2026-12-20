"""L3-N2 online Go2 adapter. One solver pool per environment batch/horizon."""

import time

import torch

if __package__:
    from .go2_n1 import INPUTS, audit, shooting, stage_heights
else:
    from go2_n1 import INPUTS, audit, shooting, stage_heights
from crocoddyl_batched_mpc.contact_graph import ContactPreviewGraph
from crocoddyl_batched_mpc.result import MPCResult

ROUTES = ("local", "height", "sqp1", "sqp4", "reject")


def merge(old, new, mask):
    return torch.where(mask.view(-1, *([1] * (old.ndim - 1))), new, old)


class OnlineSQP:
    """Stable storage for graph constants, including cost closures and contact geometry."""

    def __init__(self, tracker, args, seed):
        self.m = tracker.model
        self.d = dict(zip(INPUTS, [v.contiguous().clone() for v in (*args, seed)]))
        self.d.update(dt=tracker.dt, margin=tracker.force_margin)
        for k in (
            "force_matrix",
            "force_bound",
            "torque_limits",
            "state_weight",
            "acceleration_weight",
        ):
            self.d[k] = getattr(tracker if hasattr(tracker, k) else tracker.constraints, k)
        self.s, self.step = shooting(self.d, self.d["warm"], 4, online=True)

    def update(self, args, seed):
        d, s = self.d, self.s
        for k, v in zip(INPUTS, (*args, seed)):
            d[k].copy_(v)
        x, ref, acc, mask, anchors = args
        p = s.p
        p.x_init[:, 0].copy_(x)
        p.x_init[:, 1:].copy_(ref[:, 1:])
        for t, node in enumerate(p.stage_dynamics):
            node.contact_mask.copy_(mask[:, t])
            node.contact_positions.copy_(anchors[:, t])
        s.mask.copy_(mask)
        s.acc_target.copy_(
            acc
            + 200 * self.m.manifold.diff(ref[:, 0], x)[:, None, :18]
            + 30 * (ref[:, :1, 19:] - x[:, None, 19:])
        )
        s.bound.copy_(mask.repeat_interleave(6, -1) * (d["force_bound"] - d["margin"]))
        release = mask[:, :-1] & ~mask[:, 1:]
        upper = s.bound[:, :-1, 5::6]
        upper.copy_(torch.where(release, upper.clamp_max(30.0), upper))
        for t, (active, height) in stage_heights(mask, fixed_layout=True).items():
            s.interior[t][0].copy_(active)
            s.interior[t][1].copy_(height)

    def candidates(self, args, seed):
        self.update(args, seed)
        s = self.s
        x, ref, acc, mask, anchors = args
        fixed = mask[:, 1:] & mask[:, :-1]
        valid = (~fixed | (anchors.diff(dim=1).abs().amax(-1) < 1e-9)).all((1, 2))
        valid &= self.m.manifold.is_valid(ref).all(1)
        valid &= (
            (ref[..., 7:19] >= self.m.lower_limits) & (ref[..., 7:19] <= self.m.upper_limits)
        ).all((1, 2))
        valid &= acc.isfinite().all((1, 2)) & anchors.isfinite().all((1, 2, 3))
        valid &= (self.m.foot_positions(x[:, :19])[..., 2] >= -0.002).all(1)
        step = self.step()
        for budget in (1, 4):
            r = s.solve(args[0], step.us, iterations=budget)

            def check(xs, u, ok):
                return (audit(self.d, self.m, xs, u, ok, tensor_only=True),)

            checks = s.qp_graphs._run("physical", check, r.xs, r.us, r.feasible)[0]
            self.checks = checks
            ok = valid & checks.all(1) & r.cost.isfinite()
            yield (
                MPCResult(
                    r.xs,
                    r.us,
                    r.cost,
                    torch.where(ok, 2, 3),
                    torch.full_like(r.accepted_steps, budget),
                    ok,
                ),
                r.forces,
            )


class Backend:
    """Same compute/reset contract as ContactPreviewGraph. Retry only rejected rows."""

    def __init__(self, tracker, horizon, mode):
        if mode not in ("local", "nonlinear", "hybrid"):
            raise ValueError(mode)
        self.mode = mode
        self.tracker = tracker
        self.horizon = horizon
        self.model = tracker.model
        self.constraints = tracker.constraints
        self.local = ContactPreviewGraph(tracker, horizon)
        self.height = ContactPreviewGraph(tracker, horizon, correction=2)
        self.warm = torch.zeros_like(self.local.warm)
        self.forces = self.warm.new_zeros(tracker.batch_size, horizon, 4, 3)
        self.nl = None
        self.history = []

    def reset(self, mask=None):
        if mask is None:
            self.warm.zero_()
            self.forces.zero_()
        else:
            self.warm[mask] = 0
            self.forces[mask] = 0

    def attempts(self, args):
        if self.mode != "nonlinear":
            for idx, solver in enumerate((self.local, self.height)):
                solver.warm.copy_(self.warm)
                _, r = solver.compute(*args)
                yield idx, r, solver.forces
                if self.mode == "local":
                    return
        if self.nl is None:
            self.nl = OnlineSQP(self.tracker, args, self.warm)
        for idx, (r, f) in enumerate(self.nl.candidates(args, self.warm), 2):
            yield idx, r, f

    @torch.no_grad()
    def compute(self, x, ref, acc, mask, anchors):
        torch.cuda.synchronize(x.device)
        start = time.perf_counter()
        args = x, ref, acc, mask, anchors
        route = torch.full((len(x),), 4, device=x.device, dtype=torch.long)
        fields = None
        for idx, r, force in self.attempts(args):
            take = (route == 4) & r.usable
            route.masked_fill_(take, idx)
            self.forces.copy_(merge(self.forces, force, take))
            values = (r.xs, r.us, r.cost, r.status, r.iterations)
            fields = (
                values
                if fields is None
                else tuple(merge(a, b, take) for a, b in zip(fields, values))
            )
            if (route != 4).all():
                break
        ok = route != 4
        xs, u, cost, status, iterations = fields
        self.warm.copy_(merge(torch.zeros_like(u), torch.cat((u[:, 1:], u[:, -1:]), 1), ok))
        self.forces[~ok] = 0
        result = MPCResult(
            xs.masked_fill(~ok[:, None, None], torch.nan),
            u.masked_fill(~ok[:, None, None], torch.nan),
            cost.masked_fill(~ok, torch.nan),
            torch.where(ok, status, 3),
            iterations,
            ok,
        )
        action = result.action
        torch.cuda.synchronize(x.device)
        self.history.append((route, 1000 * (time.perf_counter() - start)))
        return action, result
