"""Verify L2-D paired replay, summarize sampling and audit deterministic PhysX runs."""

import argparse
import json
from pathlib import Path

import torch
from report_go2_sac import episode, first_episode, probe, summary

from crocoddyl_batched_mpc.sac import SAC


def read(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def audit(ck, mark, baseline):
    stats = ck["stats"]
    data = ck["replay"]["data"]
    n = ck["replay"]["total"]
    steps = (n - 16384) // 128
    if not mark <= n < mark + 128 or ck["agent"]["updates"] != 50 + steps:
        raise ValueError("budget")
    for k, v in data.items():
        torch.testing.assert_close(v[:16384], baseline[k], atol=0, rtol=0)
    d = {k: v[16384:].reshape(steps, 128, *v.shape[1:]) for k, v in data.items()}
    if any(
        not v.isfinite().all()
        for v in [*d.values(), *stats.values(), *ck["agent"]["model"].values()]
    ):
        raise ValueError("nonfinite training")
    row, ep, t = d["identity"].unbind(-1)
    done = d["terminated"] | d["truncated"]
    torch.testing.assert_close(row, torch.arange(128).expand_as(row))
    if (ep[0] != ck["offset"]).any() or t[0].any():
        raise ValueError("episode namespace")
    torch.testing.assert_close(ep[1:], ep[:-1] + done[:-1])
    torch.testing.assert_close(t[1:], (t[:-1] + 1) * ~done[:-1])
    x, y = d["obs"], d["next_obs"]
    keep = ~done[:-1]
    torch.testing.assert_close(x[1:][keep], y[:-1][keep], atol=0, rtol=0)
    torch.testing.assert_close(x[:, :, 37], y[:, :, 37])
    torch.testing.assert_close(d["action"], y[:, :, 44:47])
    goal = (x[:, :, 37] * 44).round() * 0.001
    error = (goal - y[:, :, 0]).abs()
    success = y[:, :, 55].bool() & (error <= 0.004) & (y[:, :, 1].abs() <= 0.01) & ~stats["failed"]
    torch.testing.assert_close(success, stats["success"])
    torch.testing.assert_close(d["terminated"], stats["failed"] | y[:, :, 55].bool())
    if (d["terminated"] & d["truncated"]).any() or (
        stats["completed"][y[:, :, 55].bool()] != 8
    ).any():
        raise ValueError("termination or landing count")
    torch.testing.assert_close(
        d["reward"],
        ((goal - x[:, :, 0]).abs() - error) * 100
        - 0.005
        + success.float() * 2
        - stats["failed"].float() * 3,
        atol=1e-6,
        rtol=0,
    )
    idx = stats["index"]
    size = torch.arange(16512, n + 1, 128)[:, None]
    if idx.shape != (steps, 256) or (idx >= size).any() or (idx < 0).any():
        raise ValueError("future replay")
    strat = ck["method"] == "stratified"
    prob = (179 if strat else 256) / size.double()
    for key, mask, count, part in (
        ("launch", (data["obs"][:, 39] == 0) & (data["action"][:, 2] > 0), 51, slice(179, 230)),
        ("end", data["terminated"] | data["truncated"], 26, slice(230, 256)),
    ):
        torch.testing.assert_close(stats[key], mask[idx])
        if strat:
            if not mask[idx[:, part]].all():
                raise ValueError(key)
            prob = prob + count * mask[idx].double() / mask.long().cumsum(0)[size - 1]
    prob = prob.expand_as(idx) / 256
    torch.testing.assert_close(stats["prob"], prob.float(), rtol=1e-6, atol=0)
    torch.testing.assert_close(stats["weight"], (1 / (size * prob)).float(), rtol=1e-6, atol=0)
    return dict(
        transitions=n,
        updates=ck["agent"]["updates"],
        elapsed_pair_s=ck["elapsed"],
        draws=idx.numel(),
        launch=int(stats["launch"].sum()),
        terminal=int(stats["end"].sum()),
        fresh_terminal_draws=int(((idx >= 16384) & stats["end"]).sum()),
        unique_launch=len(idx[stats["launch"]].unique()),
        critic_launch_weight_fraction=float(
            stats["weight"][stats["launch"]].sum() / stats["weight"].sum()
        ),
        critic_end_weight_fraction=float(
            stats["weight"][stats["end"]].sum() / stats["weight"].sum()
        ),
        mean_weight=float(stats["weight"].mean()),
        stopped=int(y[:, :, 55].sum()),
        success=int(success.sum()),
        failed=int(stats["failed"].sum()),
        timeout=int(d["truncated"].sum()),
        rejected=int(stats["rejected"].count_nonzero()),
        fallback=int(stats["fallback"].sum()),
        max_drift_mm=float(stats["drift"].max()) * 1000,
        alpha=float(stats["metrics"][-1, 3]),
    )


@torch.no_grad()
def main(args):
    baseline = read(args.start)["replay"]["data"]
    models = {}
    result = {}
    for mark in (25000, 50000, 75000, 100000):
        paired = {}
        for method in ("uniform", "stratified"):
            name = f"{method}_{mark}"
            path = args.path / (name + ".pt")
            if args.partial and not path.exists():
                continue
            ck = read(path)
            if ck["method"] != method:
                raise ValueError(name)
            result[name] = audit(ck, mark, baseline)
            data = ck["replay"]["data"]
            starts = data["identity"][16384:, 2] == 0
            for (row, ep, _), goal in zip(
                data["identity"][16384:][starts].tolist(),
                data["obs"][16384:, 37][starts].tolist(),
                strict=True,
            ):
                if paired.setdefault((row, ep), goal) != goal:
                    raise ValueError("paired goal mismatch")
            net = SAC("cpu")
            net.load_state_dict(ck["agent"]["model"])
            models[name] = net.eval()
            initial = data["obs"][16384].repeat(5, 1)
            initial[:, 37] = torch.arange(36, 45, 2) / 44
            a = net.policy(initial, True)[0]
            result[name]["initial_actions"] = a.tolist()
            print(
                name,
                result[name]["success"],
                result[name]["failed"],
                "gate",
                a[:, 2].tolist(),
                "stride",
                (20 + (2 * a[:, 0]).round()).tolist(),
            )
    if args.partial:
        return
    run = read(args.path / "eval" / "episodes.pt")
    d = run["data"]
    init = d["obs"][0].clone()
    init[:, 37] = 0
    if float((init - init[:1]).abs().max()) > 1e-5 or run["labels"] != ["fixed20", "rule", *models]:
        raise ValueError("evaluation layout")
    rows = []
    for i in range(len(init)):
        r = first_episode(d, i)
        goal = int(run["goal"][i])
        name = run["labels"][int(run["mode"][i])]
        if name in models:
            expected = models[name].policy(r["obs"], True)[0]
        else:
            expected = torch.zeros_like(r["action"])
            expected[:, 2] = 1
            if name == "rule":
                expected[0, 0] = (goal - 40) / 4
        torch.testing.assert_close(r["action"], expected, rtol=1e-5, atol=2e-6)
        rows.append(dict(row=i, method=name, goal=goal, **episode(r, goal)))
    evaluation = {}
    for name in run["labels"]:
        sub = [r for r in rows if r["method"] == name]
        totals = summary(sub)
        goals = [summary([r for r in sub if r["goal"] == g]) for g in range(36, 45, 2)]
        if len(sub) != 30 or any(g["n"] != 6 for g in goals):
            raise ValueError("missing evaluations")
        stride = [g["stride_mm"] for g in goals]
        dx = [g["dx_mm"] for g in goals]
        passed = (
            totals["launched"] == totals["stop"] == 30
            and totals["success"] >= 29
            and totals["error_mm"] <= 1
            and dx[-1] - dx[0] >= 6
            and all(a < b for a, b in zip(stride, stride[1:]))
            and not totals["fallback"]
            and not totals["rejected"]
            and totals["max_drift_mm"] <= 10
        )
        q = probe(models[name], init[0]) if name in models else {}
        evaluation[name] = dict(
            total=totals,
            stride=stride,
            dx=dx,
            success=[g["success"] for g in goals],
            best_q_stride=[v["best_stride_mm"] for v in q.values()],
            passed=passed,
        )
        print(name, totals["success"], totals["timeout"], stride, dx, passed)
    for key, value in (("rows", rows), ("summary", dict(training=result, evaluation=evaluation))):
        (args.path / (key + ".json")).write_text(json.dumps(value, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--start", type=Path, default=Path("artifacts/l2b/sac.pt"))
    p.add_argument("--partial", action="store_true")
    main(p.parse_args())
