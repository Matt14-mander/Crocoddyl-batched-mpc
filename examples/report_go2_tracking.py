"""Offline gate for straight-line L3-A PhysX records."""

import argparse
import json
from pathlib import Path

import torch

from crocoddyl_batched_mpc.goal_tracking import MAX_SPEED, RAPID_SPEED, straight_stride
from crocoddyl_batched_mpc.lie import quaternion_matrix


def summarize(data):
    d = data
    assert all(v.isfinite().all() for v in d.values())
    rapid = bool(d.get("rapid", False))
    vmax = RAPID_SPEED if rapid else MAX_SPEED
    count = len(d["target"])
    assert torch.equal(d["target"][:, 0], torch.tensor([0.5, 0.75, 1.0]).repeat(count // 3))
    timing = {}
    if "solve_ms" in d:
        ms = d["solve_ms"][10:50]
        assert len(d["solve_ms"]) == len(d["ticks"]) and len(ms) and (ms > 0).all()
        timing = dict(
            full_median_ms=float(d["solve_ms"][10:].median()),
            full_p95_ms=float(d["solve_ms"][10:].quantile(0.95)),
            batch=count,
            nodes=int(d["nodes"]),
            window="ticks [10,50)",
            samples=len(ms),
            mean_ms=float(ms.mean()),
            median_ms=float(ms.median()),
            p95_ms=float(ms.quantile(0.95)),
        )
    result = []
    for j, goal in enumerate(d["target"]):
        log = d["log"][:, j]
        log = log[log[:, 0].bool()]
        tick = d["ticks"][:, j]
        tick = tick[tick[:, 7] == 0]
        edges = tick[:, 0].nonzero().flatten()
        starts = tick[edges]
        n = len(edges)
        end = d["final"][j]
        strides = starts[:, 4]
        expected, finish = straight_stride(
            starts[:, 2:4], goal[None], torch.cat((strides.new_zeros(1), strides[:-1])), rapid=rapid
        )
        ticks = torch.cat((edges, edges.new_tensor([len(tick)])))
        x = torch.cat((starts[:, 2], end[:1]))
        speed = x.diff() / (ticks.diff() * 0.02)
        cruise = strides >= (99.99 if rapid else 79.99)
        mean_speed = float(speed[cruise].mean()) if cruise.any() else 0.0
        err = float((end[:2] - goal).norm())
        yaw = float(torch.atan2(*quaternion_matrix(end[3:7])[[1, 0], 0]).rad2deg())
        events = d["events"][j, : 4 * n]
        valid = bool(
            n >= 5
            and n == d["limit"][j]
            and not d["active"][j]
            and not d["failed"][j]
            and not d["timeout"][j]
            and not d["episode"][j]
            and not d["fallback"][j]
            and not d["rejected"][j]
            and d["stopped"][j]
            and d["stable"][j] >= 50
            and d["span"][j] <= 0.001
            and err <= 0.004
            and abs(yaw) <= 2
            and d["drift"][j].max() <= 0.01
            and d["count"][j] == 4 * n
            and (events[:, 5] == 20).all()
            and (events[:, 4] >= 10).all()
            and (events[:, 0] == torch.tensor([2, 0, 3, 1] * n)).all()
            and (events[1:, 1] > events[:-1, 2]).all()
            and (starts[:, 1] == torch.arange(n)).all()
            and (starts[:, 8] == 4 * torch.arange(n)).all()
            and (starts[:, 5] == 0).all()
            and (strides - expected).abs().max() < 1e-5
            and finish[-1]
            and finish.sum() == 1
            and (speed > 0).all()
            and speed[0] < speed[1] < mean_speed
            and speed[-1] < speed[-2] < mean_speed
            and abs(mean_speed - vmax) < 0.1 * vmax
        )
        overshoot = float((tick[:, 2] - goal[0]).clamp_min(0).max() * 1000)
        reverse = float((log[:, 1] < 0).float().mean())
        elapsed = len(log) * 0.25
        prefix = log[:4]
        result.append(
            dict(
                target_m=float(goal[0]),
                first_second_vx_mae_mps=float((prefix[:, 1] - prefix[:, 2]).abs().mean())
                if len(prefix) == 4
                else None,
                first_second_dx_mm=float(prefix[-1, 4] * 1000) if len(prefix) == 4 else None,
                first_second_drift_mm=float(d["stance_m"][:4, j].max() * 1000)
                if "stance_m" in d and len(prefix) == 4
                else None,
                stopped=bool(d["stopped"][j]),
                profile=int(d["profiles"][j]) if "profiles" in d else 0,
                passed=valid,
                cycles=n,
                landings=int(d["count"][j]),
                dx_m=float(end[0] - tick[0, 2]),
                dy_mm=float(end[1] * 1000),
                yaw_deg=yaw,
                error_mm=err * 1000,
                peak_overshoot_mm=overshoot,
                rapid_passed=bool(
                    valid
                    and mean_speed >= 0.020
                    and elapsed <= 60
                    and reverse <= 0.15
                    and overshoot <= 10
                )
                if rapid
                else None,
                backward_mm_4hz=float((-log[:, 1]).clamp_min(0).sum() * 250),
                backward_fraction_4hz=reverse,
                peak_reverse_mps=float((-log[:, 1]).clamp_min(0).max()),
                elapsed_s=elapsed,
                max_stance_mm=float(d["drift"][j].max() * 1000),
                stable=int(d["stable"][j]),
                stop_span_mm=float(d["span"][j] * 1000),
                max_anchor_jump_mm=float(starts[:, 5].max() * 1000),
                max_edge_delta_nm=float(starts[1:, 6].max()) if n > 1 else None,
                stride_mm=strides.tolist(),
                cycle_mps=speed.tolist(),
                cruise_mps=mean_speed,
                mean_mps=float(end[0]) / (len(log) * 0.25),
                vx_mae_4hz_mps=float((log[:, 1] - log[:, 2]).abs().mean()),
                peak_abs_y_mm=float(tick[:, 3].abs().max() * 1000),
                rejected=int(d["rejected"][j]),
                fallback=int(d["fallback"][j]),
            )
        )
    return dict(
        passed=all(r["passed"] and r["rapid_passed"] is not False for r in result),
        mpc_ticks=len(d["ticks"]),
        vmax_mps=vmax,
        timing=timing,
        rapid=rapid,
        correction=int(d.get("correction", 0)),
        flow=bool(d["flow"]) if "flow" in d else None,
        runs=result,
    )


def plot(data, report, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), layout="constrained")
    colors = ["#995625", "#217861", "#244898"]
    for j, run in enumerate(report["runs"]):
        row = data["ticks"][:, j]
        row = row[row[:, 7] == 0]
        edges = row[:, 0].nonzero().flatten()
        t = torch.arange(len(row)) * 0.02
        axes[0].plot(t, row[:, 2], color=colors[j % 3], label=f"{run['target_m']:.2f} m", lw=1.4)
        axes[0].scatter(t[edges], row[edges, 2], color=colors[j % 3], s=10)
        axes[1].plot(
            torch.arange(1, len(edges) + 1),
            torch.tensor(run["cycle_mps"]) * 1000,
            "o-",
            color=colors[j % 3],
            lw=1.5,
            ms=4,
        )
    axes[0].legend(ncols=3)
    axes[0].set(xlabel="Simulation time (s)", ylabel="Base x (m)")
    axes[1].axhline(report["vmax_mps"] * 1000, ls="--", color="#687887")
    axes[1].set(xlabel="Cycle (last includes stop)", ylabel="Cycle mean vx (mm/s)")
    v = data["log"][:, 2]
    times = (torch.arange(len(v)) + 1) * 0.25
    for i, color, label in [(1, colors[2], "Measured at 4 Hz"), (2, "#d45b1d", "Command")]:
        axes[2].plot(times, v[:, i] * 1000, color=color, label=label, lw=1.3)
    axes[2].legend(ncols=2)
    axes[2].set(xlabel="Simulation time (s)", ylabel="1 m trial vx (mm/s)")
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Go2   /   L3-A   •   PhysX straight crawl", fontsize=16)
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--plot", action="store_true")
    args = p.parse_args()
    data = torch.load(args.out / "straight.pt", map_location="cpu", weights_only=True)
    report = summarize(data)
    if args.plot:
        plot(data, report, args.out / "tracking.png")
    text = json.dumps(report, indent=2, allow_nan=False)
    print(text)
    (args.out / "summary.json").write_text(text)
    if not report["passed"]:
        raise SystemExit(1)
