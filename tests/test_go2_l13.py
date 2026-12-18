import json
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/benchmarks/go2_l13_2026-12-18"


def test_recorded_crawl(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    from audit_go2_l13 import audit

    data = json.loads((DATA / "eight.json").read_text())
    assert audit(data)["landings"] == 64
    data["rows"][0]["events"][0]["lift_tick"] = 90
    with pytest.raises(ValueError, match="clock"):
        audit(data)
    data = json.loads((DATA / "eight.json").read_text())
    data["rows"][2]["events"][1]["loaded_ticks"] = 19
    with pytest.raises(ValueError, match="landing"):
        audit(data)
    data["peer_cache_equal"] = False
    with pytest.raises(ValueError, match="reset"):
        audit(data)


def test_snapshot_prefixes(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    from benchmark_go2_l13 import truncate

    snapshots = torch.load(DATA / "eight.pt", map_location="cpu", weights_only=True)
    assert len(snapshots) == 8
    for case in snapshots:
        for n in (2, 5, 10, 20, 30):
            x, r, a, mask, p = truncate(case, n)
            assert x.shape == (8, 37) and r.shape == (8, n + 1, 37)
            assert a.shape == (8, n, 18) and mask.shape == (8, n, 4)
            assert p.shape == (8, n, 4, 3)
            fixed = mask[:, 1:] & mask[:, :-1]
            assert torch.equal(p[:, 1:][fixed], p[:, :-1][fixed])
        with pytest.raises(ValueError):
            truncate(case, 31)
