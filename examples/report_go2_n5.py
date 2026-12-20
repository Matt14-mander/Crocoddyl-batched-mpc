"""Diagnose first threshold crossings in N5 50 Hz PhysX captures."""

import argparse
import hashlib
import json
from collections import Counter
from itertools import permutations
from pathlib import Path

import torch

LEGS = ("FL", "FR", "RL", "RR")
ORDERS = list(permutations(LEGS))
SHA256 = "6e5b8c9aab1fc37e5b9c963d61ee6d9396f1cce0191b31644e71ee82a196d758"


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def diagnose(motion):
    d = motion["diag"]
    nominal_x = None
    rows = []
    for t, j in d[:, :, 11].nonzero().tolist():
        episode, index, order, completed, stride, dx, peak, wait, gained, drift, route = d[
            t, j, :11
        ].tolist()
        old = d[:t, j]
        idx = int(index - 1) % 134
        slot = min(idx // 30, 3)
        phase = (
            "start"
            if not index
            else "center"
            if idx >= 120
            else "shift"
            if idx % 30 < 14
            else "swing"
            if idx % 30 < 29
            else "land"
        )
        cycle_start = t
        while (
            cycle_start > 0
            and old[cycle_start - 1, 0] == episode
            and d[cycle_start, j, 1] not in (1, 135, 269)
        ):
            cycle_start -= 1
        prev = (
            int(old[cycle_start - 1, 2])
            if index
            and cycle_start
            and old[cycle_start - 1, 0] == episode
            and d[cycle_start, j, 1] != 1
            else None
        )
        reasons = []
        if route == 4:
            reasons.append("rejected")
        if drift > 10:
            reasons.append("drift")
        if gained and abs(dx - stride) > 10:
            reasons.append("landing_dx")
        if phase == "land" and wait > 180:
            reasons.append("timeout")
        if phase == "land" and peak < 10:
            reasons.append("clearance")
        offsets = {}
        if gained and phase == "land":
            # Horizontal._advance_cycle accumulates the planned stride at every wrap.
            history = old[old[:, 0] == episode]
            starts = history[(history[:, 1] == 1) | (history[:, 1] == 135) | (history[:, 1] == 269)]
            if len(starts):
                foot = LEGS.index(ORDERS[int(order)][slot])
                if nominal_x is None:
                    from crocoddyl_batched_mpc.models import Go2TorchDynamics

                    nominal_x = Go2TorchDynamics().contact_positions[:, 0] * 1000
                nominal = float(nominal_x[foot]) + float(starts[:-1, 4].sum())
                landed = float(motion["feet"][t, j, foot, 0]) * 1000
                last_x = None
                for event in reversed(history[:, 8].nonzero().flatten().tolist()):
                    prev_t = t - len(history) + event
                    prev_slot = (int(d[prev_t, j, 1]) - 1) % 134 // 30
                    if ORDERS[int(d[prev_t, j, 2])][prev_slot] == LEGS[foot]:
                        last_x = float(motion["feet"][prev_t, j, foot, 0]) * 1000
                        break
                offsets = dict(
                    lift_offset_mm=landed - dx - nominal,
                    touchdown_offset_mm=landed - nominal - stride,
                    support_dx_mm=landed - dx - last_x if last_x is not None else None,
                )
        rows.append(
            dict(
                tick=t,
                row=j,
                episode=int(episode),
                order=ORDERS[int(order)] if index else None,
                previous=ORDERS[prev] if prev is not None else None,
                phase=phase,
                leg=ORDERS[int(order)][slot] if phase not in ("start", "center") else None,
                sqp_failed_checks=failed_checks(motion["audit"][t, j])
                if "audit" in motion and route == 4
                else None,
                causes=reasons or ["unknown"],
                completed=int(completed),
                stride_mm=stride,
                landing_dx_mm=dx,
                peak_mm=peak,
                wait=int(wait),
                stance_mm=(motion["drift"][t, j] * 1000).tolist(),
                loads_N=motion["loads"][t, j].tolist(),
                route=int(route),
                **offsets,
            )
        )
    summary = dict(
        failures=len(rows),
        causes=dict(Counter(c for r in rows for c in r["causes"])),
        rejected_ticks=int((d[:, :, 10] == 4).sum()),
        changed_order=sum(r["previous"] is not None and r["previous"] != r["order"] for r in rows),
        rows=rows,
    )
    if "audit" in motion:
        rejected = motion["audit"][d[:, :, 10] == 4]
        summary["sqp_reject_checks"] = dict(
            Counter(k for flags in rejected for k in failed_checks(flags))
        )
    return summary


def failed_checks(flags):
    names = (
        "solver",
        "finite",
        "manifold",
        "joints",
        "force",
        "ground",
        "torque",
        "swing_force",
        "dynamics",
    )
    return [name for name, ok in zip(names, flags, strict=True) if not ok]


def score_commands(trace, runs):
    """Counterfactual command scores at 4 Hz, same state and braking for each column."""
    from crocoddyl_batched_mpc.horizontal import CrawlSpeed, requested_velocity, speed_score

    scores = []
    for j, run in enumerate(runs):
        samples = trace["log"][:, j]
        samples = samples[samples[:, 0].bool()]
        # The log has post-step XY and forward velocity only. Use pre-step XY
        # from the first MPC control tick and recover both velocity components.
        ticks = trace["ticks"][:, j]
        starts = ticks[ticks[:, 7] == 0][:1, 2:4].to(samples)
        xy = torch.cat((starts, samples[:-1, 4:6]))
        v = (samples[:, 4:6] - xy) / 0.25
        torch.testing.assert_close(v[:, 0], samples[:, 1], atol=2e-5, rtol=0)
        commands = []
        rolling = []
        cruise = []
        for other in runs[::3]:
            cap = xy.new_full((len(xy),), other["command_mps"])
            cmd = requested_velocity(xy, trace["target"][j], cap).to(v)
            commands.append(float(speed_score(v, cmd).mean()))
            h = CrawlSpeed(v[:1])
            values = torch.cat([h.score(vi[None], ci[None]) for vi, ci in zip(v, cmd, strict=True)])
            rolling.append(float(values.mean()))
            steady = (xy[:-18, 0] > 0.102) & (samples[18:, 4] < run["target_m"] - 0.182)
            cruise.append(float(values[18:][steady].mean()) if steady.any() else None)
        scores.append(
            dict(
                target_m=run["target_m"],
                command_mps=run["command_mps"],
                scores_slow_medium_fast=commands,
                rolling_scores=rolling,
                cruise_rolling_scores=cruise,
            )
        )
    return scores


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("tags", nargs="+")
    a = p.parse_args()
    assert hashlib.sha256((a.root / "frozen.pt").read_bytes()).hexdigest() == SHA256
    report = {"sha256": SHA256}
    for tag in a.tags:
        motion = load(a.root / (tag + ".motion.pt"))
        result = diagnose(motion)
        run = json.loads((a.root / (tag + ".json")).read_text())
        if tag in ("speed", "window"):
            result["velocity_scores"] = score_commands(
                load(a.root / (tag + ".trace.pt")), run["runs"]
            )
            table = result["velocity_scores"]
            result["own_command_wins"] = sum(
                row["rolling_scores"].index(max(row["rolling_scores"])) == j // 3
                for j, row in enumerate(table)
            )
            result["own_cruise_trajectory_wins"] = 0
            for goal in range(3):
                for k in range(3):
                    column = [row["cruise_rolling_scores"][k] for row in table[goal::3]]
                    if None not in column and column.index(max(column)) == k:
                        result["own_cruise_trajectory_wins"] += 1
            if (
                tag == "window"
                and (a.root / "speed.json").exists()
                and (a.root / "speed.trace.pt").exists()
            ):
                first = json.loads((a.root / "speed.json").read_text())["runs"]
                before = load(a.root / "speed.trace.pt")["log"]
                after = load(a.root / "window.trace.pt")["log"]
                result["same_motion"] = torch.equal(
                    before[:, :, [0, 1, 2, 4, 5]], after[:, :, [0, 1, 2, 4, 5]]
                )
                if result["same_motion"]:
                    result["max_reward_delta_error"] = max(
                        abs(
                            run["runs"][j]["mean_reward"]
                            - first[j]["mean_reward"]
                            - row["rolling_scores"][j // 3]
                            + row["scores_slow_medium_fast"][j // 3]
                        )
                        for j, row in enumerate(table)
                    )
        assert (
            result["failures"] == run["failures"] and result["rejected_ticks"] == run["routes"][4]
        )
        if tag == "pilot" and (a.root.parent / "n4/fixed.replay.pt").exists():
            old = load(a.root.parent / "n4/fixed.replay.pt")["data"]
            new = load(a.root / "pilot.replay.pt")["data"]
            result["bitwise_replay_match"] = {k: torch.equal(v, new[k]) for k, v in old.items()}
        if tag == "audit":
            orig = load(a.root / "open.motion.pt")
            result["same_trajectory"] = all(
                torch.equal(v, motion[k]) for k, v in orig.items() if k != "audit"
            )
        if tag == "orders":
            d = motion["diag"]
            assert torch.equal(d[21, :, 2], torch.arange(24))
            result["first_episodes"] = []
            for j in range(24):
                episode = d[d[:, j, 0] == 0, j]
                result["first_episodes"].append(
                    dict(
                        order=ORDERS[j],
                        completed=int(episode[-1, 3]),
                        failed=bool(episode[-1, 12]),
                        max_drift_mm=float(episode[-1, 9]),
                        rejects=int((episode[:, 10] == 4).sum()),
                    )
                )
        report[tag] = result
        print(
            tag,
            {
                k: v
                for k, v in result.items()
                if k not in ("rows", "first_episodes", "velocity_scores")
            },
        )
    (a.root / "diagnosis.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
