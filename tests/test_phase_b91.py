from pathlib import Path
import importlib
import pytest

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "docs/benchmarks/go2_z1_b91_2026-12-17"


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    return importlib.import_module("go2_z1_b91_analysis")


def test_lock(audit, tmp_path):
    cfg = audit.check(ARCHIVE / "lock.json")
    jobs = cfg["jobs"]
    assert len(set((c["d"], c["kg"], c["dy"]) for c in jobs)) == len(jobs) == 60
    assert set(cfg["prior_reaches"]).isdisjoint(c["d"] for c in jobs)
    assert [sum(c["panel"] == k for c in jobs) for k in audit.PANELS] == [36, 8, 8, 8]
    for c in jobs:
        assert sorted(c["order"]) == sorted(audit.ARMS)
        assert c["actions"]["fixed"] == [-120, 0, 0, 0, 0]
        assert c["actions"]["xyz"][:3] == c["actions"]["both"][:3]
        assert c["actions"]["both"][4] == (
            4 if c["dy"] > 0 else -4 if c["dy"] < 0 else 0
        )
    path = tmp_path / "changed.json"
    path.write_bytes((ARCHIVE / "lock.json").read_bytes() + b" ")
    with pytest.raises(ValueError):
        audit.check(path)


def test_archive(audit, tmp_path):
    s = audit.build(ARCHIVE, tmp_path)
    expected = audit.read(ARCHIVE / "summary.json")
    for arm in audit.ARMS:
        q = s["all"][arm]
        assert q["n"] == 60 and q["requests"] == 960
        assert q["ok"] == sum(s[p][arm]["ok"] for p in audit.PANELS)
        assert q["ok_at3"] <= q["ok"]
        for k in (
            "ok",
            "ok_at3",
            "tcp_mm",
            "J3_headroom",
            "margin_N",
            "accepted",
            "converged",
        ):
            assert q[k] == pytest.approx(expected["all"][arm][k])
        if arm != "fixed":
            cmp = q["comparisons"]["fixed"]
            assert q["ok"] - s["all"]["fixed"]["ok"] == len(cmp["gains"]) - len(
                cmp["losses"]
            )
