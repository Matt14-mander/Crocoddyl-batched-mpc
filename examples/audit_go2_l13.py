"""Audit recorded L1.3 outcomes independently of Isaac Sim."""

import argparse
import json
import math
from pathlib import Path


def audit(data):
    def require(ok, label):
        if not ok:
            raise ValueError(label)

    rows = data["rows"]
    n = data.get("envs", 8)
    require(n in (8, 32, 128) and [r["row"] for r in rows] == list(range(n)), "row identity")
    require(data["peer_cache_equal"] and data["reset_tick"] == 100, "reset")
    nodes = data.get("nodes", 5)
    require(nodes in (2, 5, 10), "horizon")
    require(
        data["switch_windows"] >= 16 * n * (nodes - 1) and data["mixed_ticks"] > 0,
        "contact coverage",
    )
    starts = set()
    errors = []
    drifts = []
    goals = [36, 38, 40, 42, 44, 40, 38, 42] * (n // 8)
    goals[0] = 40
    for r, goal in zip(rows, goals):
        i = r["row"]
        err = abs(r["dx_mm"] - goal)
        require(
            r["goal_mm"] == goal and err <= 4 and abs(r["dy_mm"]) <= 10 and r["stable_ticks"] == 50,
            "endpoint",
        )
        errors.append(err)
        require(
            len(r["drift_mm"]) == 4 and all(0 <= v <= 10 for v in r["drift_mm"]), "stance drift"
        )
        drifts.extend(r["drift_mm"])
        events = r["events"]
        order = ["RR", "FR", "RL", "FL"] if i == 0 or i % 2 else ["RL", "FL", "RR", "FR"]
        require([e["leg"] for e in events] == order * 2, "foot order")
        prev = 125 if i == 0 else 0
        starts.add(events[0]["lift_tick"])
        for e in events:
            require(prev < e["lift_tick"] < e["recovery_tick"] <= data["mpc_ticks"], "clock")
            require(
                e["loaded_ticks"] == 20
                and 10 <= e["placement_mm"] <= 30
                and e["clearance_mm"] >= 10,
                "landing",
            )
            prev = e["recovery_tick"]
    require(len(starts) >= 7, "stagger")
    require(math.isclose(data["solves_s"], n * data["mpc_ticks"] / data["elapsed_s"]), "throughput")
    return dict(
        landings=n * 8,
        distinct_start_ticks=len(starts),
        max_error_mm=max(errors),
        max_drift_mm=max(drifts),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("report", type=Path)
    args = p.parse_args()
    print(json.dumps(audit(json.loads(args.report.read_text())), allow_nan=False))
