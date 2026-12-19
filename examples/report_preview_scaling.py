"""Audit C4 archived rows before producing the scaling table."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean

from check_preview_scaling import BATCHES, EXPECTED, LIMITS, SHA, TICKS


def audit(root):
    rows = []
    for t, cap in LIMITS.items():
        status = warm = None
        for n in BATCHES:
            if n > cap:
                continue
            data = json.loads((root / f"t{t}_b{n}.json").read_text())
            if data["sha"] != SHA or data["iterations"] != 16:
                raise ValueError("input or budget")
            if n == 8:
                warm = data["warm_usable"]
            if len(warm) != 8 or data["warm_usable"] != [k * n // 8 for k in warm]:
                raise ValueError("warm count mismatch")
            if [r["batch"] for r in data["rows"]] != [b for b in BATCHES if min(b, cap) == n]:
                raise ValueError("batch grid")
            for row in data["rows"]:
                b = row["batch"]
                samples = row["samples"]
                if (
                    row["physical"] != n
                    or row["nodes"] != t
                    or tuple(s["tick"] for s in samples) != TICKS
                ):
                    raise ValueError("shape or tick")
                codes = [s["status8"] for s in samples]
                if status is None:
                    status = codes
                if codes != status or any(len(c) != 8 for c in codes):
                    raise ValueError("status mismatch")
                for s in samples:
                    if (
                        s["usable"] != sum(c in (0, 2) for c in s["status8"]) * b // 8
                        or not 0 < s["ms"] < math.inf
                    ):
                        raise ValueError("availability or timing")
                ms = mean(s["ms"] for s in samples)
                good = sum(s["usable"] for s in samples)
                if (
                    good != EXPECTED[t] * b // 8
                    or row["ms"] != ms
                    or row["usable_s"] != good * 1000 / (ms * 8)
                    or row["rows_s"] != b * 1000 / ms
                ):
                    raise ValueError("summary mismatch")
                if not 0 < row["allocated_mib"] <= row["reserved_mib"]:
                    raise ValueError("memory")
                rows.append(row)
    return sorted(rows, key=lambda r: (r["nodes"], r["batch"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    for r in audit(p.parse_args().root):
        print(
            "|",
            r["nodes"],
            "|",
            r["batch"],
            "|",
            r["physical"],
            "|",
            " | ".join(
                f"{r[k]:.2f}" for k in ("ms", "rows_s", "usable_s", "allocated_mib", "reserved_mib")
            ),
            "|",
        )
