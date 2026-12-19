"""Check archived D trials independently of Isaac Lab."""

import json
from pathlib import Path

import pytest


def test_physical_grid(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "examples"))
    from audit_go2_l13 import audit
    from audit_go2_l15d import compare

    folder = root / "docs/benchmarks/go2_l15d_2026-12-19"
    result = compare(folder)
    assert result["scale"]["landings"] == 1024
    assert [result["physical"][t]["passed"] for t in (2, 5, 10)] == [True, True, False]
    for suffix, mode in (("repeat", "graph"), ("tensor", "tensor")):
        f = json.loads((folder / f"b8t10full{suffix}.failure.json").read_text())
        assert f["mode"] == mode and f["first_reject"][1] == 121 and f["reject_status"][1] == 3
    data = json.loads((folder / "b128t2full.json").read_text())
    data["rows"][-1]["drift_mm"][0] = 10.1
    with pytest.raises(ValueError, match="stance drift"):
        audit(data)
