"""Audit real cycle transitions and fit terminal twin critics on matched PhysX trials."""

import argparse
import json
from pathlib import Path

import torch

from crocoddyl_batched_mpc.cycle_sac import CycleReplay
from crocoddyl_batched_mpc.sac import SAC


def audit(raw, fine=None):
    d = raw["data"]
    row, ep, cycle = d["identity"].T
    expected = torch.arange(768)
    order = (row * 3 + cycle).argsort()
    assert torch.equal((row * 3 + cycle)[order], expected)
    assert torch.equal(ep, (row == 255).long())
    assert torch.equal(cycle == 2, d["terminated"]) and not d["truncated"].any()
    assert torch.equal(d["landings"], (cycle + 1) * 4)
    assert all(v.isfinite().all() for v in d.values())
    mm = torch.where(cycle == 2, 18 + (row % 17) / 4, 20)
    if fine is not None:
        mm = torch.where(cycle == 2, fine[row % 85], 20)
    torch.testing.assert_close(mm, d["stride_mm"], rtol=0, atol=2e-6)
    if fine is not None:
        mm = torch.where(cycle == 2, fine[row % 85], 20)
    torch.testing.assert_close(mm, 20 + d["action"][:, 0] * 2)
    assert torch.equal(d["obs"][:, 1], raw["goal"][row])
    assert torch.equal(d["obs"][:, 2], 3 - cycle)
    assert (d["end"] > d["start"]).all()
    for a, b in (("end", "start"), ("next_obs", "obs")):
        one = d[a][order].reshape(256, 3, -1)[:, :2]
        two = d[b][order].reshape(256, 3, -1)[:, 1:]
        assert torch.equal(one, two)
    log = raw["log"]
    assert log.isfinite().all()
    assert torch.equal(raw["goal"], 58 + torch.arange(256) // 17 % 5)
    t = torch.arange(len(log))[:, None] * 50
    included = (t < d["end"]) & (t + 50 > d["start"])
    assert (log[:, row, 0][included] == ep.expand(len(log), -1)[included]).all()
    start = d["start"] // 50
    end = (d["end"] - 1) // 50
    assert torch.equal(log[end, row, 4], d["terminated"])
    goal = raw["goal"][row] * 0.001
    # Sum logged whole steps, then remove the unused head and tail fractions.
    total = (log[:, row, 3] * included).sum(0)
    head = (goal - log[start, row, 1]).abs() - (goal - d["obs"][:, 0]).abs()
    tail = (goal - d["next_obs"][:, 0]).abs() - (goal - log[end, row, 2]).abs()
    total -= (head + tail) * 100 - 0.005 * ((d["start"] % 50 + (-d["end"]) % 50) / 50)
    bonus = log[end, row, 7] * 2
    exact = ((goal - d["obs"][:, 0]).abs() - (goal - d["next_obs"][:, 0]).abs()) * 100
    exact += bonus - 0.005 * (d["end"] - d["start"]) / 50
    delta = torch.maximum((total - d["reward"]).abs(), (exact - d["reward"]).abs())
    assert delta.max() < 1e-5, delta.max()
    f = raw["final"]
    e = f["events"]
    assert (e[:, :, 5] == 20).all() and (e[:, :, 4] >= 10).all()
    assert (e[:, :, 0] == torch.tensor([2, 0, 3, 1] * 3)).all()
    assert (f["stable"] >= 50).all() and f["stopped"].all() and f["drift"].max() <= 0.010
    assert (e[row, cycle * 4, 1] * 4 >= d["start"]).all()
    assert (e[row, cycle * 4 + 3, 2] * 4 < d["end"]).all()
    starts = d["start"][cycle == 0].unique()
    assert len(starts) >= 3 and (d["start"][row == 255] > 16 * 50).all()
    return dict(
        transitions=len(row),
        max_reward_delta=float(delta.max()),
        starts=starts.tolist(),
        min_stop=int(f["stable"].min()),
        max_drift_mm=float(f["drift"].max() * 1000),
        landed=e.shape[0] * e.shape[1],
        solves=raw["solves"],
        success=int((bonus > 0).sum()),
    ), {k: v[order[2::3][:-1]] for k, v in d.items()}


def features(x):
    return torch.stack((x[:, 0] * 10, (x[:, 1] - 60) / 2, x[:, 2] / 3, x[:, 3]), 1)


def fit(d, seed, method):
    torch.manual_seed(seed)
    net = SAC("cpu", obs=4, actions=1, seed=seed)
    x = features(d["obs"])
    a = d["action"]
    y = d["reward"]

    def score(state, action):
        if method != "direct":
            action = action - state[:, 3:]
        return net.values(net.q, state, action)

    for _ in range(1500):
        q = score(x[:170], a[:170])
        loss = (q - y[:170]).square().mean()
        if method == "ranking":
            # Preserve absolute calibration and emphasize close pairs within a goal.
            def pairs(z):
                v = z.reshape(-1, 10, 17)
                return (v.unsqueeze(-1) - v.unsqueeze(-2)) / 0.01

            logits = pairs(q)
            labels = pairs(y[:170]).sigmoid().expand_as(logits)
            loss = loss + 0.1 * torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
        net.opts[1].zero_grad()
        loss.backward()
        net.opts[1].step()
    with torch.no_grad():
        # Score every candidate at the same held-out observation for each target.
        fixed = x[170:].reshape(5, 17, 4)[:, 8]
        grid = torch.linspace(-1, 1, 401)
        pred = score(fixed.repeat_interleave(401, 0), grid.repeat(5)[:, None]).amin(0).view(5, 401)
        truth = y[170:].view(5, 17)
        sampled = pred[:, ::25]
        idx = torch.arange(5)
        optimum = truth.argmax(1)
        choice = sampled.argmax(1)
        dense = 18 + pred.argmax(1) * 0.01
        bias = sampled[idx, optimum] - truth[idx, optimum]
        return dict(
            seed=seed,
            hits=int((choice == optimum).sum()),
            truth_mm=(18 + optimum / 4).tolist(),
            chosen_mm=(18 + choice / 4).tolist(),
            dense_mm=dense.tolist(),
            span_mm=float(dense[-1] - dense[0]),
            optimal_bias=bias.tolist(),
            q_mae=(sampled - truth).abs().mean(1).tolist(),
            selected_error_mm=(
                d["next_obs"][170:, 0].view(5, 17)[idx, choice] * 1000 - torch.arange(58, 63)
            )
            .abs()
            .tolist(),
            regret=(truth[idx, optimum] - truth[idx, choice]).tolist(),
            predicted=sampled.tolist(),
            measured=truth.tolist(),
        )


def run(path):
    torch.set_num_threads(1)
    raw = torch.load(path / "cycles.pt", map_location="cpu", weights_only=True)
    result, d = audit(raw)
    print(result, flush=True)
    replay = CycleReplay("cpu", 1024)
    replay.add(raw["data"])
    torch.manual_seed(37)
    agent = SAC("cpu", obs=4, actions=1)
    batch = replay.sample()
    stats = agent.update(batch)
    assert stats.isfinite().all()
    result["smoke_update"] = stats.tolist()
    for name in ("direct", "relative", "ranking"):
        result[name] = []
        for seed in range(37, 40):
            record = fit(d, seed, name)
            result[name].append(record)
            print(
                name, seed, record["hits"], record["dense_mm"], record["optimal_bias"], flush=True
            )
    (path / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False))


def refine(path):
    report = json.loads((path / "report.json").read_text())
    names = ("direct", "relative", "ranking")
    chosen = torch.tensor([v["dense_mm"] for name in names for v in report[name]]).T
    goals = torch.arange(58, 63)[:, None]
    probes = ((goals - 40 - 0.30).clamp_min(18) + torch.arange(8) * 0.05).clamp_max(22)
    actions = torch.cat((probes, chosen), 1)
    summary, d = audit(
        torch.load(path / "fine.pt", map_location="cpu", weights_only=True), actions.flatten()
    )
    reward = d["reward"].view(3, 5, 17).mean(0)
    error = (d["next_obs"][:, 0].view(3, 5, 17) * 1000 - goals).abs().mean(0)
    best = reward[:, :8].argmax(1)
    oracle = probes[torch.arange(5), best]
    summary["probe_best_mm"] = oracle.tolist()
    summary["probe_reward"] = reward[:, :8].tolist()
    summary["probe_mm"] = probes.tolist()
    summary["probe_error_mm"] = error[:, :8].tolist()
    for i, name in enumerate(names):
        sl = slice(8 + 3 * i, 11 + 3 * i)
        diff = actions[:, sl] - oracle[:, None]
        summary[name] = dict(
            stride_bias_mm=diff.mean(1).tolist(),
            stride_mae_mm=diff.abs().mean(1).tolist(),
            endpoint_mae_mm=error[:, sl].mean(1).tolist(),
            mean_error_mm=float(error[:, sl].mean()),
            max_mean_error_mm=float(error[:, sl].max()),
            measured_reward=reward[:, sl].tolist(),
            mean_span_mm=float((actions[-1, sl] - actions[0, sl]).mean()),
            optimal_q_mae=torch.tensor([v["optimal_bias"] for v in report[name]])
            .abs()
            .mean(0)
            .tolist(),
        )
    (path / "fine.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print("probe best", oracle)
    for name in names:
        print(name, {k: v for k, v in summary[name].items() if k != "measured_reward"})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--refine", action="store_true")
    args = p.parse_args()
    (refine if args.refine else run)(args.path)
