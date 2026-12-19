"""Offline L2-F2 audit. A missing or incomplete simulation must fail."""

import argparse
import json
from pathlib import Path

import torch


def summarize(data):
    d = data
    rows = torch.arange(512)
    group = rows % 6
    limits = torch.tensor([4, 5, 5, 4, 6, 10])[group]
    valid = torch.arange(10) < limits[:, None]
    slots = torch.arange(40)
    landed = slots < 4 * limits[:, None]
    e = d["events"]
    schedule = d["schedule"] * valid
    error = d["pos"][:, 0] * 1000 - d["goals"]
    dx = (d["pos"][:, 0] - d["initial"]) * 1000
    # Last node of each cycle is measured at the next edge or the settled endpoint.
    end = torch.where(torch.roll(valid, -1, 1), torch.roll(d["measured"], -1, 1), dx[:, None])
    end[:, -1] = dx
    residual = (end - schedule.cumsum(1)).abs() * valid
    invalid = d["active"] | d["invalid"] | d["failed"] | ~d["stopped"]
    invalid |= (
        (group != d["group"]) | (limits != d["limits"]) | (d["episode"] != (rows == 0).long())
    )
    invalid |= (d["fallback"] != 0) | (d["rejected"] != 0) | (d["stable"] < 50)
    invalid |= (d["count"] != 4 * limits) | (d["jumps"] > 1e-9) | (d["torque"] > 0.3)
    invalid |= (d["drift"].amax(1) > 0.010) | (d["pos"][:, 1].abs() > 0.01) | (error.abs() > 0.5)
    invalid |= (d["cumulative"] < d["drift"]).any(1)
    invalid |= ((schedule - d["commanded"]).abs() > 1e-4).any(1)
    invalid |= (schedule.sum(1) - d["goals"]).abs() > 1e-5
    invalid |= (((schedule < 18) | (schedule > 22)) & valid).any(1)
    for i, expected in enumerate(
        (
            [20] * 4,
            [18, 19, 20, 21, 22],
            [22, 21, 20, 19, 18],
            [18, 22] * 2,
            None,
            [20] * 5 + [21.6] * 5,
        )
    ):
        if expected is not None:
            invalid[group == i] |= (
                schedule[group == i, : len(expected)] - schedule.new_tensor(expected)
            ).abs().amax(1) > 1e-5
    invalid[group == 4] |= schedule[group == 4, :6].std(1) < 1e-5
    invalid |= (d["ticks"][:, 0] <= 100) & (rows == 0)
    invalid |= (d["ticks"][:, 0] <= 0) | ((d["ticks"].diff() < 530) & valid[:, 1:]).any(1)
    order = torch.tensor([2, 0, 3, 1] * 10)
    bad = (
        (e[:, :, 0] != order) | (e[:, :, 5] != 20) | (e[:, :, 4] < 10) | (e[:, :, 2] <= e[:, :, 1])
    )
    invalid |= (bad & landed).any(1) | ((e[:, 1:, 1] <= e[:, :-1, 2]) & landed[:, 1:]).any(1)
    invalid |= ((d["ticks"][:, 1:] <= e[:, 3:-1:4, 2]) & valid[:, 1:]).any(1)
    invalid |= ((d["ticks"] >= e[:, ::4, 1]) & valid).any(1)
    for v in d.values():
        invalid |= ~v.reshape(512, -1).isfinite().all(1)
    groups = {}
    for i, name in enumerate("ABCDEF"):
        idx = group == i
        n = int(limits[idx][0])
        groups[name] = dict(
            rows=int(idx.sum()),
            cycles=n,
            failed=int(invalid[idx].sum()),
            stride_mean_mm=d["commanded"][idx, :n].mean(0).tolist(),
            cycle_end_mean_mm=end[idx, :n].mean(0).tolist(),
            max_cycle_error_mm=float(residual[idx].max()),
            mean_dx_mm=float(dx[idx].mean()),
            max_error_mm=float(error[idx].abs().max()),
            max_lateral_mm=float(d["pos"][idx, 1].abs().max() * 1000),
            max_anchor_jump_mm=float(d["jumps"][idx].max() * 1000),
            max_edge_nm=float(d["first"][idx].max()),
            max_window_nm=float(d["torque"][idx].max()),
            max_drift_mm=float(d["drift"][idx].max() * 1000),
            max_cumulative_by_foot_mm=(d["cumulative"][idx].amax(0) * 1000).tolist(),
            min_stable_ticks=int(d["stable"][idx].min()),
            landings=int(d["count"][idx].sum()),
        )
    starts = d["ticks"][:, 0].unique().tolist()
    return dict(
        passed=not invalid.any() and len(starts) >= 6,
        invalid=rows[invalid].tolist(),
        starts=starts,
        landings=int(d["count"].sum()),
        stopped=int(d["stopped"].sum()),
        rejected=int((d["rejected"] != 0).sum()),
        fallback_ticks=int(d["fallback"].sum()),
        groups=groups,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    result = summarize(torch.load(args.out / "rows.pt", map_location="cpu", weights_only=True))
    report = json.dumps(result, indent=2, allow_nan=False)
    print(report)
    (args.out / "summary.json").write_text(report)
    if not result["passed"]:
        raise SystemExit(1)
