"""Check cohort identity before aggregating transitions separately from trajectories."""

import csv
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / "docs/benchmarks/go2_n32_n41_2026-12-19"


def summarize(folder):
    def key(row):
        return tuple(row[k] for k in ("T", "gait", "mu", "floor", "kg"))

    for path in sorted(folder.glob("*.json")):
        if path.stem in {"manifest", "impact_compare"}:
            continue
        data = json.loads(path.read_text())
        T = data[0]["T"]
        old = json.loads((BASE / f"cuda_{T}.json").read_text())
        if path.name.startswith("nominal"):
            old = [r for r in old if r["floor"] == 1.0 and r["mu"] == 0.6]
        assert sorted(map(key, data)) == sorted(map(key, old))
        for g in ("walk", "trot"):
            rows = [r for r in data if r["gait"] == g]
            previous = [r for r in old if r["gait"] == g]
            totals = {
                k: sum(r[k] for r in rows)
                for k in (
                    "accepted",
                    "qp_converged",
                    "settled",
                    "feasible",
                    "clear",
                    "all_gates",
                    "anchor_ok",
                    "approach_ok",
                    "unilateral_ok",
                    "circular_ok",
                    "impulse_ok",
                    "impact_ok",
                )
            }
            yield dict(
                file=path.name,
                gait=g,
                cases=len(rows),
                events=len(rows) * T // 5,
                old_clear=sum(r["clear"] for r in previous),
                old_impact=sum(r["impact_ok"] for r in previous),
                force_only=sum(r.get("force_only_ok", r["feasible"]) for r in rows),
                max_reset_error=max(r["reset_error"] for r in rows),
                **totals,
            )


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    rows = list(summarize(folder))
    with (folder / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
