"""L2-E fixed continuation values on the 5 x 5 PhysX launch matrix."""

import argparse
import json
from pathlib import Path

import torch
from report_go2_sac import episode, first_episode

from crocoddyl_batched_mpc.sac import SAC

GAMMA = 0.99
METHODS = ("TD1", "TD5", "TD20", "cycle", "MC")


def windows(reward, split, method):
    """Return discounted reward sum, next index and bootstrap weight per start.

    One episode per row, terminal at T, split is first observation of cycle two.
    """
    b, t = reward.shape
    start = torch.arange(t, device=reward.device).expand(b, t)
    if method == "MC":
        end = torch.full_like(start, t)
    elif method == "cycle":
        end = torch.where(start < split[:, None], split[:, None], t)
    elif method in METHODS:
        end = (start + int(method[2:])).clamp_max(t)
    else:
        raise ValueError(method)
    discount = GAMMA ** torch.arange(t + 1, dtype=torch.float64, device=reward.device)
    prefix = torch.nn.functional.pad((reward * discount[:-1]).cumsum(1), (1, 0))
    value = (prefix.gather(1, end) - prefix[:, :-1]) / discount[:-1]
    return value.float(), end.clamp_max(t - 1), (discount[end - start] * (end < t)).float()


def ranking(pred, truth):
    """Rows are goals, columns are ordered stride candidates."""
    if not pred.isfinite().all():
        raise ValueError("invalid prediction")
    chosen = pred.argmax(1)
    loss = truth.amax(1) - truth.gather(1, chosen[:, None]).flatten()
    left, right = torch.triu_indices(5, 5, 1)
    order = (pred[:, left] - pred[:, right]) * (truth[:, left] - truth[:, right])
    return dict(
        best=(chosen + 18).tolist(),
        matches=int((chosen == truth.argmax(1)).sum()),
        pair_accuracy=float((order > 0).double().mean()),
        regret=float(loss.mean()),
        scores=pred.tolist(),
    )


def trajectories(run):
    d = run["data"]
    if len(run["goal"]) != 150:
        raise ValueError("expected 150 rows")
    rows = []
    groups = [[] for _ in range(25)]
    for i in range(150):
        r = first_episode(d, i)
        g = int(run["goal"][i])
        m = int(run["mode"][i])
        if g not in range(36, 45, 2) or m not in range(5):
            raise ValueError("layout")
        expected = torch.zeros_like(r["action"])
        expected[:, 2] = 1
        expected[0, 0] = (m - 2) * 0.5
        torch.testing.assert_close(r["action"], expected, rtol=0, atol=0)
        e = episode(r, g)
        if (
            not e["stop"]
            or e["timeout"]
            or e["rejected"]
            or e["fallback"]
            or e["first_leg"] != "RL"
            or e["stride_mm"] != 18 + m
            or e["drift_mm"] > 10
        ):
            raise ValueError((i, e))
        x = r["obs"]
        y = r["next_obs"]
        goal = (x[:, 37] * 44).round() * 0.001
        expected_reward = (
            ((goal - x[:, 0]).abs() - (goal - y[:, 0]).abs()) * 100
            - 0.005
            + 2 * r["success"].float()
        )
        torch.testing.assert_close(r["reward"], expected_reward, rtol=0, atol=1e-6)
        # Node 531 begins the next shift after four recovered contacts and centering.
        split = int(((x[:, 38] * 1080).round() >= 531).nonzero()[0, 0])
        if r["completed"][split - 1] != 4:
            raise ValueError("cycle boundary")
        groups[(g - 36) // 2 * 5 + m].append(i)
        rows.append(
            dict(
                **e,
                goal=g,
                slot=m,
                split=split,
                discounted=float(
                    (r["reward"] * GAMMA ** torch.arange(len(x), dtype=torch.double)).sum()
                ),
            )
        )
    lengths = {r["steps"] for r in rows}
    if len(lengths) != 1 or any(len(group) != 6 for group in groups):
        raise ValueError("unbalanced or unequal episodes")
    t = lengths.pop()
    init = d["obs"][0].clone()
    init[:, 37] = 0
    if (init - init[0]).abs().max() > 1e-5:
        raise ValueError("initial mismatch")
    order = torch.tensor(groups)

    def grid(key):
        return torch.tensor([r[key] for r in rows], dtype=torch.double)[order].reshape(5, 5, 6)

    metrics = {
        k: grid(k).mean(2).tolist()
        for k in ("reward", "discounted", "dx_mm", "error_mm", "success")
    }
    metrics.update(
        steps=t,
        split=grid("split").unique().tolist(),
        landings=sum(r["landings"] for r in rows),
        max_drift_mm=max(r["drift_mm"] for r in rows),
        stopped=len(rows),
        rejected=sum(r["rejected"] for r in rows),
        fallback=sum(r["fallback"] for r in rows),
        cell_max_drift_mm=grid("drift_mm").amax(2).tolist(),
        max_return_span=float((grid("discounted").amax(2) - grid("discounted").amin(2)).max()),
    )
    for k in ("reward", "discounted", "error_mm"):
        z = torch.tensor(metrics[k], dtype=torch.double)
        top = (-z if k == "error_mm" else z).topk(2)
        metrics[k + "_best"] = (top.indices[:, 0] + 18).tolist()
        metrics[k + "_gap"] = (top.values[:, 0] - top.values[:, 1]).tolist()
    xa = torch.cat([d["obs"][:t], d["action"][:t]], -1).transpose(0, 1)
    train = order[:, :4].flatten()
    test = order[:, 4:]
    return (
        metrics,
        xa[train],
        d["reward"][:t].T[train],
        grid("split").long().reshape(25, 6)[:, :4].flatten(),
        xa[test, 0],
        grid("discounted")[:, :, 4:].mean(2),
    )


@torch.no_grad()
def scores(model, x):
    return model.values(model.q, x[..., :56], x[..., 56:]).amin(0).mean(1).reshape(5, 5).cpu()


def fit(method, seed, xa, reward, split, test, truth, steps):
    torch.manual_seed(seed)
    model = SAC(xa.device)
    opt = model.opts[1]
    b, t = reward.shape
    returns, end, weight = windows(reward, split, method)
    rng = torch.Generator(device=xa.device).manual_seed(seed + 100)
    row = torch.randint(b, (steps, 256), generator=rng, device=xa.device)
    time = torch.randint(t, (steps, 256), generator=rng, device=xa.device)
    # Equal launch coverage across all five methods.
    time[:, :64] = 0
    results = {}
    for k, (i, j) in enumerate(zip(row, time), 1):
        with torch.no_grad():
            z = xa[i, end[i, j]]
            q = model.values(model.target, z[:, :56], z[:, 56:]).amin(0)
            y = returns[i, j] + weight[i, j] * q
        z = xa[i, j]
        pred = model.values(model.q, z[:, :56], z[:, 56:])
        loss = (pred - y).square().mean(1).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            for p, online in zip(model.target.parameters(), model.q.parameters()):
                p.lerp_(online, model.tau)
        if k in (704, steps):
            s = scores(model, test)
            results[k] = dict(**ranking(s, truth), mae=float((s - truth).abs().mean()))
    return results


def main(args):
    run = torch.load(args.out / "episodes.pt", map_location="cpu", weights_only=True)
    metrics, x, r, split, test, truth = trajectories(run)
    print("matrix", metrics, flush=True)
    existing = {}
    for method in ("uniform", "stratified"):
        for mark in (25000, 50000, 75000, 100000):
            name = f"{method}_{mark}"
            ck = torch.load(args.source / (name + ".pt"), map_location="cpu", weights_only=True)
            model = SAC("cpu")
            model.load_state_dict(ck["agent"]["model"])
            existing[name] = ranking(scores(model, test), truth)

    def save(name, obj):
        (args.out / (name + ".json")).write_text(json.dumps(obj, indent=2, allow_nan=False))

    save("matrix", dict(metrics=metrics, existing=existing, heldout=truth.tolist()))
    if args.rescore:
        results = json.loads(
            (args.out / "ablation.json").read_text(),
            object_hook=lambda d: {int(k) if k.isdigit() else k: v for k, v in d.items()},
        )["runs"]
    else:
        results = trials_on_device(args, x, r, split, test, truth)
    d = run["data"]
    for trials in results.values():
        for checkpoints in trials.values():
            for entry in checkpoints.values():
                torch.testing.assert_close(
                    entry["best"], ranking(torch.tensor(entry["scores"]), truth)["best"]
                )
                keep = torch.zeros_like(run["mode"], dtype=torch.bool)
                for g, stride in enumerate(entry["best"]):
                    ids = (
                        ((run["goal"] == 36 + 2 * g) & (run["mode"] == stride - 18))
                        .nonzero()
                        .flatten()
                    )
                    keep[ids[4:]] = True
                final = d["next_obs"][metrics["steps"] - 1, keep, 0]
                entry["lookup_error_mm"] = float((final * 1000 - run["goal"][keep]).abs().mean())
                entry["lookup_success"] = int(d["success"][metrics["steps"] - 1, keep].sum())
    summarize(results, save)


def trials_on_device(args, x, r, split, test, truth):
    x, r, split, test = [v.to(args.device) for v in (x, r, split, test)]
    results = {}
    for seed in (37, 38, 39):
        for method in METHODS:
            trial = fit(method, seed, x, r, split, test, truth, args.steps)
            results.setdefault(method, {})[seed] = trial
            print(seed, method, trial[args.steps]["best"], trial[args.steps]["regret"], flush=True)
    return results


def summarize(results, save):
    summary = {}
    for method, trials in results.items():
        summary[method] = {
            k: {
                key: sum(v[k][key] for v in trials.values()) / 3
                for key in (
                    "matches",
                    "regret",
                    "pair_accuracy",
                    "mae",
                    "lookup_error_mm",
                    "lookup_success",
                )
            }
            for k in trials[37]
        }
    print(summary)
    save("ablation", dict(summary=summary, runs=results))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=Path("artifacts/l2d"))
    p.add_argument(
        "--rescore", action="store_true", help="Recompute lookup from saved offline scores"
    )
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--device", default="cpu")
    main(p.parse_args())
