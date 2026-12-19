"""Independent audit of L1.5-D full gait trials and matched throughput windows."""

import argparse
import json
import math
from pathlib import Path

from audit_go2_l13 import audit


def read(folder, n, t, full):
    path = folder / f"b{n}t{t}{'full' if full else ''}.json"
    d = json.loads(path.read_text())
    if (d["mode"], d["envs"], d["nodes"], d["reset_tick"], d["peer_cache_equal"]) != (
        "graph",
        n,
        t,
        100,
        True,
    ):
        raise ValueError(f"identity/reset mismatch {path}")
    expected = (117, 112, 1400, 1463, n * 8) if full else (20, 15, 187, 250, n - 1)
    if (
        tuple(d[k] for k in ("steps", "measured_steps", "measured_ticks", "mpc_ticks", "landings"))
        != expected
    ):
        raise ValueError(f"workload mismatch {path}")
    if not (
        d["mixed_ticks"] > 0
        and d["switch_windows"] > 0
        and 0 < d["peak_allocated_mib"] <= d["peak_reserved_mib"] < math.inf
        and 0 < d["solve_mean_ms"] < math.inf
        and 0 < d["window_s"] < math.inf
    ):
        raise ValueError("invalid coverage or measurement")
    for k, count in (
        ("effective_transitions_s", d["measured_steps"]),
        ("closed_loop_rows_s", d["measured_ticks"]),
    ):
        if not math.isclose(d[k], n * count / d["window_s"]):
            raise ValueError("throughput mismatch")
    return d


def compare(folder):
    physical = {}
    for t in (2, 5, 10):
        failure = folder / f"b8t{t}full.failure.json"
        if failure.exists():
            if (folder / f"b8t{t}full.json").exists():
                raise ValueError("ambiguous trial")
            f = json.loads(failure.read_text())
            if (
                (f["mode"], f["nodes"], f["envs"]) != ("graph", t, 8)
                or len(f["failed"]) != 8
                or not any(f["failed"])
                or not 0 < f["tick"] <= 1463
            ):
                raise ValueError("invalid failure")
            physical[t] = dict(
                passed=False, tick=f["tick"], failed=f["failed"], rejected=f["mpc_rejected"]
            )
            continue
        d = read(folder, 8, t, True)
        events = [e for r in d["rows"] for e in r["events"]]
        physical[t] = dict(
            passed=True,
            **audit(d),
            min_clearance_mm=min(e["clearance_mm"] for e in events),
            max_lateral_mm=max(abs(r["dy_mm"]) for r in d["rows"]),
            transitions_s=d["effective_transitions_s"],
            solve_ms=d["solve_mean_ms"],
        )
    windows = {}
    for n, t in ((8, 5), (32, 5), (128, 5), (128, 2)):
        d = read(folder, n, t, False)
        windows[f"b{n}t{t}"] = {
            k: d[k]
            for k in (
                "solve_mean_ms",
                "solve_p95_ms",
                "peak_allocated_mib",
                "peak_reserved_mib",
                "effective_transitions_s",
                "closed_loop_rows_s",
            )
        }
    scale = read(folder, 128, 2, True)
    return dict(physical=physical, windows=windows, scale=audit(scale))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    print(json.dumps(compare(parser.parse_args().folder), indent=2, allow_nan=False))
