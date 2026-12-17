"""The data checks run without native robotics libraries."""

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def analysis(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    return importlib.import_module("go2_z1_loop_analysis")


def test_delivered_window_and_pairing(analysis):
    t = np.arange(5.0)
    signal = np.array([[0.0, 0], [0.01, 0], [0, 0.01], [0, 0], [0, 0]])

    def trace(d):
        z = np.column_stack([d, d])
        raw = z.copy()
        raw[0] = np.nan
        return dict(raw=raw, plant=z * 0.5, guidance=z * 0.9, torque=z, d=d, t=t, duration=3.0)

    baseline = trace(signal * 0)
    a = trace(signal)
    result = analysis.pair(a, baseline)
    assert result["coverage"] == pytest.approx(0.75)
    for prefix in ("base", "com"):
        assert result[prefix + "_raw"] == pytest.approx(1.0)
        assert result[prefix + "_guidance"] == pytest.approx(0.9)
        assert result[prefix + "_plant"] == pytest.approx(0.5)
        assert result[prefix + "_all"] == pytest.approx(0.5)
    with pytest.raises(AssertionError):
        analysis.pair(a, dict(baseline, t=t + 0.001))
    with pytest.raises(ValueError):
        analysis.pair(a, a)


def test_tail_isolated(analysis):
    root = Path(__file__).resolve().parents[1]
    path = root / "docs/benchmarks/go2_z1_loop_2026-12-17/tail/probe.jsonl"
    r = analysis.probe(path)
    assert (
        r["warm"]["failures_3"] == r["prefix"]["failures_3"] == ["high_low-0-50", "high_low-1-50"]
    )
    assert r["tail"]["failures_3"] == r["cold"]["failures_3"] == []
    assert all(row["velocity_gap_index"] == row["cut"] for row in r["warm"]["mid"])
