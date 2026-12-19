"""Audit L2-E3-B first episodes, including odd-distance interpolation."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

import torch
from go2_launch_selector import LaunchSelector
from report_go2_sac import episode, first_episode, summary

from crocoddyl_batched_mpc.sac import SAC


def validate_events(r, record):
    count = record["landings"]
    events = r["events"][-1, :count]
    order = torch.tensor([2, 0, 3, 1] * 2) ^ int(record["first_leg"] == "RR")
    if not torch.equal(events[:, 0].long(), order[:count]):
        raise ValueError("foot order")
    if (
        (events[:, 5] != 20).any()
        or (events[:, 4] < 10).any()
        or (events[:, 2] <= events[:, 1]).any()
        or (events[1:, 1] <= events[:-1, 2]).any()
    ):
        raise ValueError("landing recovery")
    if record["stop"] and int(r["stop_ticks"][-1]) < 50:
        raise ValueError("short stop")
    torch.testing.assert_close(r["drift_by_leg"].amax(-1), r["drift"])


def evaluate(rows):
    if len(rows) != 54:
        raise ValueError("expected 54 episodes per controller")
    goals = {}
    for g in range(36, 45):
        sub = [r for r in rows if r["goal"] == g]
        if len(sub) != 6:
            raise ValueError("unbalanced")
        goals[g] = dict(
            strides=[r["stride_mm"] for r in sub],
            dx_mm=mean(r["dx_mm"] for r in sub),
            mae_mm=mean(r["error_mm"] for r in sub),
            max_error_mm=max(r["error_mm"] for r in sub),
            success=sum(r["success"] for r in sub),
            drift_mm=max(r["drift_mm"] for r in sub),
        )
    seen = [r for r in rows if r["goal"] % 2 == 0]
    odd = [r for r in rows if r["goal"] % 2]
    exact = sum(r["stride_mm"] == r["goal"] // 2 for r in seen)
    nearest = sum(r["stride_mm"] in (r["goal"] // 2, r["goal"] // 2 + 1) for r in odd)
    ordered = all(
        None not in a["strides"] + b["strides"] and max(a["strides"]) <= min(b["strides"])
        for a, b in zip(list(goals.values()), list(goals.values())[1:])
    )
    a, b = summary(seen), summary(odd)
    physical = all(
        r["stop"]
        and r["landings"] == 8
        and r["drift_mm"] <= 10
        and not (r["failed"] or r["fallback"] or r["rejected"] or r["timeout"])
        for r in rows
    )
    return dict(
        seen=a,
        odd=b,
        goals=goals,
        exact=exact,
        nearest=nearest,
        monotone=ordered,
        physical=physical,
        passed=physical
        and ordered
        and exact == 30
        and a["error_mm"] <= 0.5
        and b["error_mm"] <= 1.5,
    )


@torch.no_grad()
def report(root, launch, actors):
    run = torch.load(root / "episodes.pt", map_location="cpu", weights_only=True)
    d = run["data"]
    labels = [
        "fixed20",
        "rule",
        "uniform_100000",
        "stratified_100000",
        *(f"{m}_{s}" for m in ("F3", "F4") for s in (37, 38, 39)),
    ]
    if run["labels"] != labels or d["obs"].shape[1] != 540:
        raise ValueError("layout")
    init = d["obs"][0].clone()
    init[:, 37] = 0
    delta = float((init - init[0]).abs().max())
    if delta > 1e-5:
        raise ValueError("initial state mismatch")
    hashes = {}
    groups = {}
    for j, name in enumerate(labels):
        rows = []
        indices = (run["mode"] == j).nonzero().flatten()
        if j >= 2:
            path = (actors if j < 4 else launch) / f"{name}.pt"
            hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
            if j < 4:
                model = SAC("cpu")
                ck = torch.load(path, map_location="cpu", weights_only=True)
                if ck["agent"]["updates"] != 704 or ck["method"] != name.split("_")[0]:
                    raise ValueError("actor checkpoint")
                model.load_state_dict(ck["agent"]["model"])
            else:
                q = LaunchSelector(path, "cpu").scores(d["obs"][0, indices])
                saved = run["launch_scores"][name]
                if not saved.isfinite().all():
                    raise ValueError("nonfinite scores")
                torch.testing.assert_close(q, saved, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(q.argmax(1), saved.argmax(1))
        for pos, i in enumerate(indices.tolist()):
            r = first_episode(d, i)
            goal = int(run["goal"][i])
            row = episode(r, goal)
            validate_events(r, row)
            expected = torch.zeros_like(r["action"])
            expected[:, 2] = 1
            if name == "rule":
                expected[0, 0] = (goal - 40) / 4
            if 2 <= j < 4:
                expected = model.policy(r["obs"], True)[0]
            elif j >= 4:
                expected[0, 0] = (int(saved[pos].argmax()) - 2) * 0.5
                row["scores"] = saved[pos].tolist()
            torch.testing.assert_close(r["action"], expected, atol=3e-6, rtol=1e-5)
            rows.append(
                dict(
                    **row,
                    row=i,
                    goal=goal,
                    stop_ticks=int(r["stop_ticks"][-1]),
                    drift_by_leg_mm=(r["drift_by_leg"][-1] * 1000).tolist(),
                )
            )
        info = evaluate(rows)
        info["drift_by_leg_mm"] = [max(r["drift_by_leg_mm"][k] for r in rows) for k in range(4)]
        groups[name] = info
        (root / f"{name}.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
        print(
            name,
            info["exact"],
            info["nearest"],
            info["seen"]["error_mm"],
            info["odd"]["error_mm"],
            [v["strides"][0] for v in info["goals"].values()],
            info["passed"],
        )
    result = dict(
        initial_delta=delta,
        mpc_ticks=run["ticks"],
        hashes=hashes,
        groups=groups,
        stable={m: all(groups[f"{m}_{s}"]["passed"] for s in (37, 38, 39)) for m in ("F3", "F4")},
    )
    (root / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--launch", type=Path, default=Path("artifacts/l2e3a"))
    p.add_argument("--actors", type=Path, default=Path("artifacts/l2d"))
    a = p.parse_args()
    report(a.root, a.launch, a.actors)
