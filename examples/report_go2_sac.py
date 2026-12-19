"""Audit first episodes and diagnose how often replay trains the launch decision."""

import argparse
import json
from pathlib import Path
from statistics import mean

import torch

from crocoddyl_batched_mpc.sac import SAC

LABELS = ("fixed20", "rule", "initial", "trained")


def first_episode(d, row):
    end = d["terminated"][:, row] | d["truncated"][:, row]
    if not end.any():
        raise ValueError("incomplete episode")
    n = int(end.long().argmax()) + 1
    r = {k: v[:n, row] for k, v in d.items()}
    if any(not v.isfinite().all() for v in r.values()):
        raise ValueError("nonfinite")
    identity = r["identity"]
    if (
        (identity[:, 0] != row).any()
        or identity[:, 1].any()
        or not torch.equal(identity[:, 2], torch.arange(n))
    ):
        raise ValueError("identity mismatch")
    torch.testing.assert_close(r["obs"][1:], r["next_obs"][:-1], atol=0, rtol=0)
    return r


def episode(r, goal):
    x = r["obs"]
    y = r["next_obs"]
    a = r["action"]
    if not torch.allclose(x[:, 37] * 44, torch.full_like(x[:, 37], goal)) or (a.abs() > 1).any():
        raise ValueError("goal/action")
    launch = (x[:, 39] == 0) & (a[:, 2] > 0)
    torch.testing.assert_close(launch, (x[:, 39] == 0) & (y[:, 39] > 0))
    if int(launch.sum()) > 1:
        raise ValueError("repeated launch")
    j = int(launch.long().argmax()) if launch.any() else None
    stride = None
    if j is not None:
        stride = int((a[j, 0] * 2).round()) + 20
        if not ((r["command"][j:, 0] * 576).round() == stride).all():
            raise ValueError("stride mismatch")
    stop = bool(y[-1, 55]) and not bool(r["failed"][-1])
    error = abs(float(y[-1, 0]) * 1000 - goal)
    if stop and int(r["completed"][-1]) != 8:
        raise ValueError("missing recovery")
    if bool(r["success"][-1]) != (stop and error <= 4 and abs(float(y[-1, 1])) <= 0.01):
        raise ValueError("arrival")
    residual = r["residual_ticks"]
    return dict(
        steps=len(x),
        time_s=len(x) * 0.25,
        launch_s=None if j is None else j * 0.25,
        stride_mm=stride,
        first_leg=None if j is None else ("RR" if a[j, 1] > 0 else "RL"),
        gate0=float(a[0, 2]),
        gate_max=float(a[:, 2].max()),
        forward0=float(a[0, 0]),
        dx_mm=float(y[-1, 0] - x[0, 0]) * 1000,
        dy_mm=float(y[-1, 1] - x[0, 1]) * 1000,
        error_mm=error,
        stop=stop,
        success=bool(r["success"][-1]),
        timeout=bool(r["truncated"][-1]),
        failed=bool(r["failed"][-1]),
        drift_mm=float(r["drift"].max()) * 1000,
        landings=int(r["completed"][-1]),
        rejected=bool(r["rejected"].any()),
        fallback=int(r["fallback"][-1]),
        gate_steps=int((x[:, 39] == 0).sum()),
        residual_steps=int((residual > 0).sum()),
        residual_ticks=int(residual.sum()),
        residual_nonzero_steps=int(((residual > 0) & (a[:, 0] != 0)).sum()),
        reward=float(r["reward"].sum()),
    )


def summary(rows):
    def avg(k):
        v = [r[k] for r in rows if r[k] is not None]
        return mean(v) if v else None

    def total(k):
        return sum(r[k] for r in rows)

    times = [r["time_s"] for r in rows if r["success"]]
    return dict(
        n=len(rows),
        launched=sum(r["stride_mm"] is not None for r in rows),
        **{
            k: total(k)
            for k in (
                "stop",
                "success",
                "timeout",
                "failed",
                "landings",
                "rejected",
                "fallback",
                "steps",
                "gate_steps",
                "residual_steps",
                "residual_nonzero_steps",
                "residual_ticks",
            )
        },
        **{
            k: avg(k)
            for k in ("launch_s", "gate0", "forward0", "stride_mm", "dx_mm", "error_mm", "reward")
        },
        max_gate=max(r["gate_max"] for r in rows),
        max_drift_mm=max(r["drift_mm"] for r in rows),
        success_time_s=mean(times) if times else None,
    )


def sampling(trial, ck, device):
    # Reproduce the actual L2-B GPU index stream, including replacement.
    d = trial["data"]
    rng = torch.Generator(device=device).manual_seed(38)
    draws = torch.stack(
        [
            torch.randint(n, (256,), device=device, generator=rng)
            for n in range(10112, len(d["obs"]) * 128 + 1, 128)
        ]
    ).cpu()
    torch.testing.assert_close(rng.get_state(), ck["replay"]["rng"])
    if len(draws) != ck["agent"]["updates"]:
        raise ValueError("update count")
    x = d["obs"].flatten(0, 1)
    a = d["action"].flatten(0, 1)
    gate = x[:, 39] == 0
    launch = gate & (a[:, 2] > 0)
    took = launch[draws]
    # Pair each completed first episode with its actual launch slot, excluding post-reset rows.
    first = d["identity"][..., 1] == 0
    starts = launch.view_as(first) & first
    ends = d["terminated"] & first
    if not (starts.sum(0) == 1).all() or not (ends.sum(0) == 1).all():
        raise ValueError("expected one completed warmup episode per row")
    stride = (d["command"][..., 0] * starts).sum(0).mul(576).round()
    slot_error = (stride - (d["obs"][0, :, 37] * 22).round()).abs()
    returns = (d["reward"] * first).sum(0)
    by_error = {}
    for e in range(5):
        mask = slot_error == e
        if mask.any():
            by_error[e] = dict(
                count=int(mask.sum()),
                success=int((d["success"][:, mask] & first[:, mask]).sum()),
                mean_return=float(returns[mask].mean()),
            )
    if not torch.equal(d["identity"].flatten(0, 1), ck["replay"]["data"]["identity"]):
        raise ValueError("trial/replay identity mismatch")
    return dict(
        warmup_by_stride_error_mm=by_error,
        draws=draws.numel(),
        gate=int(gate[draws].sum()),
        launch=int(took.sum()),
        unique_launch=len(draws[took].unique()),
        updates_without_launch=int((~took.any(1)).sum()),
        policy_launch=int((took & (draws >= 10112)).sum()),
        policy_terminal=int(
            (
                d["terminated"].flatten()[draws]
                & (x[draws][..., 39] > 0)
                & (d["identity"][..., 1].flatten()[draws] > 0)
            ).sum()
        ),
    )


def probe(model, state, matched=False):
    """Compare canonical actions at reset, holding residual inputs and leg choice fixed."""
    actions = state.new_zeros(6, 3)
    actions[1:, 0] = torch.linspace(-1, 1, 5, device=state.device)
    actions[1:, 2] = 1
    result = {}
    for g in range(36, 45, 2):
        x = state.repeat(6, 1)
        x[:, 37] = g / 44
        if matched:
            action = model.policy(x[:1], True)[0][0]
            actions[:, 1:] = action[1:]
            actions[0, 2] = 0
            if action[2] <= 0:
                return None
        q = model.values(model.q, x, actions).amin(0)
        if not q.isfinite().all():
            raise ValueError("nonfinite critic")
        result[g] = dict(
            wait=float(q[0]),
            stride_q=q[1:].tolist(),
            best_stride_mm=int(q[1:].argmax()) + 18,
            ideal_minus_wait=float(q[1 + (g - 36) // 2] - q[0]),
        )
    return result


@torch.no_grad()
def report(out, source, device):
    def load(p):
        return torch.load(p, weights_only=True, map_location="cpu")

    run = load(out / "episodes.pt")
    d = run["data"]
    trial = load(source / "trial.pt")
    ck = load(source / "sac.pt")
    if run["updates"] != ck["agent"]["updates"]:
        raise ValueError("checkpoint")
    init = d["obs"][0].clone()
    init[:, 37] = 0
    delta = float((init - init[:1]).abs().max())
    if delta > 1e-5:
        raise ValueError(f"initial mismatch {delta}")
    rows = []
    models = []
    for state in (trial["initial"], ck["agent"]["model"]):
        model = SAC(device)
        model.load_state_dict(state)
        models.append(model)
    for i in range(len(init)):
        goal = int(run["goal"][i])
        mode = int(run["mode"][i])
        r = first_episode(d, i)
        a = r["action"]
        if mode < 2:
            expected = torch.zeros_like(a)
            expected[:, 2] = 1
            if mode == 1:
                expected[0, 0] = (goal - 40) / 4
        else:
            expected = models[mode - 2].policy(r["obs"].to(device), True)[0].cpu()
        torch.testing.assert_close(a, expected, atol=2e-6, rtol=1e-5)
        rows.append(dict(row=i, method=LABELS[mode], goal=goal, **episode(r, goal)))
    groups = {}
    for name in LABELS:
        sub = [r for r in rows if r["method"] == name]
        groups[name] = dict(total=summary(sub), goals={})
        for g in range(36, 45, 2):
            part = [r for r in sub if r["goal"] == g]
            if len(part) != 6:
                raise ValueError("unbalanced groups")
            groups[name]["goals"][g] = summary(part)
        print(name, groups[name]["total"])
    stats = sampling(trial, ck, device)
    print(stats)
    probes = {name: probe(model, init[0].to(device)) for name, model in zip(LABELS[2:], models)}
    probes["trained_matched"] = probe(models[-1], init[0].to(device), matched=True)
    print(probes["trained_matched"])
    result = dict(
        updates=run["updates"],
        initial_delta=delta,
        mpc_ticks=run["ticks"],
        sampling=stats,
        critics=probes,
        groups=groups,
    )
    for file, obj in (("rows", rows), ("summary", result)):
        (out / (file + ".json")).write_text(json.dumps(obj, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=Path("artifacts/l2b"))
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    report(args.out, args.source, args.device)
