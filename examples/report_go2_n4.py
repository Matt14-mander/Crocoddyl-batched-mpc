"""Compare only the first measured episodes. Preserve the original fixed-crawl gate."""

import argparse
import json
from pathlib import Path

import torch
from report_go2_tracking import summarize


def compare(folder):
    rows = []
    initial = None
    for name in ("rule", "random", "trained"):
        trace = torch.load(folder / f"{name}.trace.pt", map_location="cpu", weights_only=True)
        start = trace["ticks"][0, :, 2:4]
        if initial is None:
            initial = start
        torch.testing.assert_close(initial, start, atol=1e-6, rtol=0)
        for j, r in enumerate(summarize(trace)["runs"]):
            events = trace["events"][j, : r["landings"]]
            measured = events[:, 3]
            cmd = torch.tensor(r["stride_mm"], dtype=measured.dtype).repeat_interleave(4)[
                : len(events)
            ]
            assert torch.isfinite(measured).all()
            assert (events[:, 5] == 20).all() and (events[:, 4] >= 10).all()
            finished = bool(
                r["stopped"]
                and r["stable"] >= 50
                and r["stop_span_mm"] <= 1
                and r["error_mm"] <= 4
                and abs(r["yaw_deg"]) <= 2
                and r["max_stance_mm"] <= 10
                and not r["fallback"]
                and not r["rejected"]
                and not trace["failed"][j]
                and not trace["timeout"][j]
                and r["landings"] == 4 * r["cycles"]
            )
            rows.append(
                dict(
                    policy=name,
                    target_m=r["target_m"],
                    dx_m=r["dx_m"],
                    vx_mae_mm_s=r["vx_mae_4hz_mps"] * 1000,
                    endpoint_mm=r["error_mm"],
                    drift_mm=r["max_stance_mm"],
                    elapsed_s=r["elapsed_s"],
                    stable_ticks=r["stable"],
                    stopped=r["stopped"],
                    landed=r["landings"],
                    max_step_error_mm=float((measured - cmd).abs().max()) if len(events) else None,
                    first_legs=events[::4, 0].long().tolist(),
                    failed=bool(trace["failed"][j]),
                    timeout=bool(trace["timeout"][j]),
                    arrived_stable=finished,
                    original_gate=r["rapid_passed"],
                )
            )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    rows = compare(args.folder)
    (args.folder / "comparison.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    for r in rows:
        print(
            r["policy"],
            r["target_m"],
            *[round(r[key], 4) for key in ("dx_m", "vx_mae_mm_s", "endpoint_mm", "drift_mm")],
            r["landed"],
            r["stable_ticks"],
            r["arrived_stable"],
            r["original_gate"],
        )
