"""Cross-check the paired PhysX runs independently from the Isaac process exit code."""

import argparse
import json
from pathlib import Path

import torch


def verify(root):
    def read(tag):
        return json.loads((root / (tag + ".json")).read_text())

    def motion(tag):
        return torch.load(root / (tag + ".motion.pt"), weights_only=True, map_location="cpu")

    control = read("control")
    corrected = read("extended")
    baseline = motion("control")
    assert len(control["cases"]) == 20 and control["failures"] == 20
    assert all(r["source_tick"] == r["first_failure"] for r in control["cases"])
    assert corrected["passed"] == 20 and corrected["failures"] == 0 and not corrected["routes"][-1]
    for a, b in zip(control["cases"], corrected["cases"], strict=True):
        assert (a["row"], a["episode"]) == (b["row"], b["episode"])
        assert b["end"] - b["start"] == a["end"] - a["start"] + 6
        assert b["passed"] and b["drift_mm"] <= 10 and b["max_error_mm"] <= 10
    d = motion("extended")["diag"]
    assert not d[:, :, 11].any() and not (d[:, :, 10] == 4).any()
    peak = float(d[:, :, 9].max())
    error = float((d[:, :, 5] - d[:, :, 4]).abs()[d[:, :, 8].bool()].max())
    assert peak <= 10 and error <= 10
    rows = read("free")
    assert len(rows) == 8 and all(r["passed"] for r in rows)
    assert rows[-1]["rejects"] == 1 and rows[-1]["held"]
    assert rows[6]["refused"] == 1
    data = torch.load(root / "free.pt", weights_only=True, map_location="cpu")["data"]
    assert not data[:, :7, 0].any() and not (data[:, :7, 7] == 4).any()
    assert data[42, -1, 7] == 4 and data[42, -1, 8] == 0
    assert not data[50:, -1, 17].any() and not data[:, :, 14].any()
    assert all(r["order"] == r["pattern"] and r["requests"] == 8 for r in rows[:-1])
    assert min(rows[3]["period_s"]["FL"]) > max(rows[2]["period_s"]["FL"])
    summary = dict(
        recovered=corrected["passed"],
        all_rows_drift_mm=peak,
        all_rows_stride_error_mm=error,
        routes=corrected["routes"],
        free_routes=torch.bincount(data[:, :7, 7].long().flatten(), minlength=5).tolist(),
        recovered_groups=sum(len(r["order"]) for r in rows),
        individual_feet=sum(code.bit_count() for r in rows for code in r["order"]),
        max_free_drift_mm=max(r["drift_mm"] for r in rows),
        max_free_error_mm=max(r["max_error_mm"] for r in rows),
        fault_held=True,
    )
    if (root.parent / "n5/pilot.motion.pt").exists():
        old = motion("../n5/pilot")
        summary["original_equal"] = {k: torch.equal(v, baseline[k]) for k, v in old.items()}
        assert all(summary["original_equal"].values())
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    summary = verify(root)
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("PASS", summary)
