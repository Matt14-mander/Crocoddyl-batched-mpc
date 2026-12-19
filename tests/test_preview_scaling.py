import json
import shutil
from pathlib import Path

import pytest


def test_c4_grid(monkeypatch, tmp_path):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "examples"))
    from report_preview_scaling import audit

    for f in (root / "docs/benchmarks/go2_l15c4_2026-12-19").glob("*.json"):
        shutil.copyfile(f, tmp_path / f.name)
    rows = audit(tmp_path)
    assert len(rows) == 25
    assert sum(r["physical"] == r["batch"] for r in rows) == 20
    path = tmp_path / "t30_b32.json"
    record = json.loads(path.read_text())
    record["rows"][0]["samples"][0]["status8"][0] = 99
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="status mismatch"):
        audit(tmp_path)
