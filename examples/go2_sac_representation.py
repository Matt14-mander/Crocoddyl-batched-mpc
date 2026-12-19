"""L2-E3-A: launch-time value representations on the frozen L2-E matrix."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from go2_sac_credit import ranking, trajectories, windows
from torch import nn
from torch.nn import functional as F

from crocoddyl_batched_mpc.sac import SAC, mlp

DIGEST = "ccca5ca164f17d617e2e0b9eabfa0de61e27751bf0b3c9aba770b0ae67f1906e"
SEEDS = (37, 38, 39)
STEPS = (704, 3000)


class GoalValues(nn.Module):
    def __init__(self):
        super().__init__()
        self.goal = nn.Sequential(nn.Linear(1, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU())
        self.head = mlp(55 + 32, 5)

    def forward(self, x):
        g = self.goal((x[..., 37:38] * 44 - 40) / 4)
        return self.head(torch.cat([x[..., :37], x[..., 38:], g], -1))


def networks(method):
    if method in ("F1", "F3"):
        return SAC("cpu").q
    if method == "F2":
        return nn.ModuleList([mlp(56, 5) for _ in range(2)])
    if method == "F4":
        return nn.ModuleList([GoalValues() for _ in range(2)])
    raise ValueError(method)


def values(nets, method, x):
    # [goal, repeat, candidate, state+action] -> [twin, goal, repeat, candidate]
    if method in ("F1", "F3"):
        return torch.stack([q(x).squeeze(-1) for q in nets])
    return torch.stack([q(x[:, :, 0, :56]) for q in nets])


def pair_loss(pred, target, pairs):
    # Soft labels encode relative return gaps. No absolute offset is identifiable.
    left, right = pairs
    logits = (pred[..., left] - pred[..., right]) / 0.1
    labels = ((target[..., left] - target[..., right]) / 0.1).sigmoid()
    return F.binary_cross_entropy_with_logits(logits, labels.expand_as(logits))


def centered(x):
    return x - x.mean(-1, keepdim=True)


def predict(nets, method, x):
    q = values(nets, method, x)
    if method == "F3":
        return centered(q).mean(0).mean(1)
    return q.amin(0).mean(1)


def evaluate(q, truth, error, relative=False):
    scores = ranking(q, truth)
    chosen = q.argmax(1)
    best = truth.argmax(1)
    rows = torch.arange(5)
    selected = error[rows, chosen]
    bias = q - truth
    endpoints = {}
    for i in (0, 4):
        rivals = torch.arange(5) != best[i]
        endpoints[36 + 2 * i] = dict(
            optimal_bias=None if relative else float(bias[i, best[i]]),
            centered_mae=float(centered(bias)[i].abs().mean()),
            optimal_margin=float(q[i, best[i]] - q[i, rivals].max()),
            stride_bias_mm=int(chosen[i] - best[i]),
            lookup_error_mm=float(selected[i]),
        )
    return dict(
        **scores,
        endpoints=endpoints,
        mae=None if relative else float(bias.abs().mean()),
        centered_mae=float(centered(bias).abs().mean()),
        span_mm=int(chosen[-1] - chosen[0]),
        distinct=int(chosen.unique().numel()),
        lookup_error_mm=float(selected.mean()),
        passed=bool(
            scores["matches"] == 5
            and scores["pair_accuracy"] >= 0.90
            and scores["regret"] <= 0.01
            and selected.mean() <= 0.5
        ),
    )


def fit(method, seed, train, target, test, truth, error, out):
    torch.manual_seed(seed)
    nets = networks(method).to(train.device)
    opt = torch.optim.Adam(nets.parameters(), lr=0.0003)
    pairs = torch.triu_indices(5, 5, 1, device=train.device)
    results = {}
    for step in range(1, STEPS[-1] + 1):
        pred = values(nets, method, train)
        loss = (pred - target).square().mean()
        if method in ("F3", "F4"):
            rank = pair_loss(pred, target, pairs)
            loss = rank if method == "F3" else loss + 0.1 * rank
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in STEPS:
            with torch.no_grad():
                scores = predict(nets, method, test).cpu()
                results[step] = evaluate(scores, truth, error, method == "F3")
    path = out / f"{method}_{seed}.pt"
    torch.save(dict(model=nets.state_dict(), method=method, seed=seed, step=step), path)
    with torch.no_grad():
        restored = networks(method).to(train.device)
        restored.load_state_dict(
            torch.load(path, map_location=train.device, weights_only=True)["model"]
        )
        torch.testing.assert_close(predict(restored, method, test).cpu(), scores, rtol=0, atol=0)
    return results


def prepare(source, device):
    path = source / "episodes.pt"
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Expected the archived L2-E trajectories paired with F0")
    run = torch.load(path, map_location="cpu", weights_only=True)
    metrics, x, r, split, test, truth = trajectories(run)
    if metrics["discounted_best"] != list(range(18, 23)):
        raise ValueError("unexpected objective")
    train = x[:, 0].reshape(5, 5, 4, 59).transpose(1, 2)
    test = test.reshape(5, 5, 2, 59).transpose(1, 2)
    for z in (train, test):
        torch.testing.assert_close(z[..., :56], z[:, :, :1, :56].expand_as(z[..., :56]))
    target = windows(r, split, "MC")[0][:, 0].reshape(5, 5, 4).transpose(1, 2)
    error = torch.empty(5, 5)
    for i in range(5):
        for j in range(5):
            ids = ((run["goal"] == 36 + 2 * i) & (run["mode"] == j)).nonzero().flatten()[4:]
            pos = run["data"]["next_obs"][metrics["steps"] - 1, ids, 0]
            error[i, j] = (1000 * pos - (36 + 2 * i)).abs().mean()
    return train.to(device), target.to(device), test.to(device), truth, error


def main(args):
    args.out.mkdir(parents=True, exist_ok=False)
    data = prepare(args.source, args.device)
    truth, error = data[-2:]
    archive = json.loads((args.source / "ablation.json").read_text())["runs"]["MC"]
    results = {"F0": {}}
    for seed in SEEDS:
        baseline = {}
        for step in STEPS:
            old = archive[str(seed)][str(step)]
            baseline[step] = evaluate(torch.tensor(old["scores"]), truth, error)
            if baseline[step]["best"] != old["best"]:
                raise ValueError("F0 mismatch")
        results["F0"][seed] = baseline
    for method in ("F1", "F2", "F3", "F4"):
        results[method] = {}
        for seed in SEEDS:
            trial = fit(method, seed, *data, args.out)
            results[method][seed] = trial
            final = trial[STEPS[-1]]
            print(method, seed, final["best"], final["pair_accuracy"], final["passed"], flush=True)
    report = dict(sha256=DIGEST, truth=truth.tolist(), error_mm=error.tolist(), runs=results)
    (args.out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("artifacts/l2e"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    main(parser.parse_args())
