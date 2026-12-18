"""Pair matching L1.4 trials. Refuse partial and mismatched measurements."""

import argparse
import json
import math
from pathlib import Path

from audit_go2_l13 import audit


def compare(folder):
    pairs = []
    runs = [(8, ""), (32, ""), (128, "")]
    if any(folder.glob("*_128_repeat.json")):
        runs.append((128, "_repeat"))
    for n, suffix in runs:
        values = []
        for mode in ("legacy", "tensor"):
            d = json.loads((folder / f"{mode}_{n}{suffix}.json").read_text())
            if (
                d["mode"],
                d["envs"],
                d["steps"],
                d["measured_steps"],
                d["measured_ticks"],
                d["mpc_ticks"],
                d["reset_tick"],
                d["peer_cache_equal"],
                d["landings"],
            ) != (mode, n, 20, 15, 187, 250, 100, True, n - 1):
                raise ValueError(f"workload mismatch {mode} {n}")
            if not math.isclose(n * 15 / d["window_s"], d["effective_transitions_s"]):
                raise ValueError("transition count mismatch")
            values.append(d)
        left, right = values
        for key in ("mixed_ticks", "switch_windows"):
            if left[key] != right[key]:
                raise ValueError(f"schedule mismatch {key}")
        pairs.append(
            dict(
                envs=n,
                repeat=bool(suffix),
                throughput_ratio=right["effective_transitions_s"] / left["effective_transitions_s"],
                peak_allocated_ratio=right["peak_allocated_mib"] / left["peak_allocated_mib"],
                mean_ms_outside_solve=[
                    1000 * d["window_s"] / 187 - d["solve_mean_ms"] for d in values
                ],
            )
        )
    full = json.loads((folder / "tensor_8_full.json").read_text())
    if full["mode"] != "tensor" or full["mpc_ticks"] != 1463 or full["landings"] != 64:
        raise ValueError("unexpected full run")
    return dict(physical=audit(full), comparisons=pairs)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    print(json.dumps(compare(p.parse_args().folder), indent=2, allow_nan=False))
