import csv
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/benchmarks/go2_z1_m19"


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    import whole_body_m19 as run
    import whole_body_m19_sac as sac

    return run, sac


def table(name):
    with (DATA / name).open() as f:
        return list(csv.DictReader(f))


def test_causal_sensing(modules):
    run, _ = modules
    for filtered, steps in [(False, 5), (True, 25)]:
        sensor = run.Sensor("mixed", 19, filtered)
        assert [sensor.deliver(1.0) for _ in range(steps + 1)] == [0.0] * steps + [1.0]
    x = np.zeros(24)
    sensor = run.Sensor("high", 19, True)
    _, after, _ = sensor.measure(x, x, x)
    before, _, _ = sensor.measure(x, x, x)
    np.testing.assert_array_equal(after, before)
    assert not x.any()


def test_policy_inputs(modules):
    run, sac = modules
    c = run.scenario(
        dict(kg=3.5, dy=0, goal=(700, 500, 30), actions={"scaled": [0] * 5}),
        "mixed",
        19,
        "step",
        0.25,
    )
    args = (np.zeros(49), 0.5, np.zeros(5), np.arange(6))
    obs = sac.encode(c, *args)
    assert obs.shape == (73,)
    np.testing.assert_allclose(obs[-4:], [0.5 * np.cos(np.pi / 6), 0.25, 0.7, 0])
    np.testing.assert_array_equal(obs[-10:-4], np.arange(6))
    np.testing.assert_array_equal(
        obs, sac.encode(dict(c, delta=-0.5, plant_offset=(0, -0.05, 0)), *args)
    )
    c["trace"] = [(0.5, 0.375)]
    assert sac.encode(c, *args)[-1] == 0.5
    c["trace"].append((0.501, 0))
    with pytest.raises(ValueError):
        sac.encode(c, *args)
    np.testing.assert_array_equal(sac.project(np.ones(5), np.zeros(5)), [2.5, 2, 1.5, 0.25, 0.25])
    with pytest.raises(ValueError):
        sac.project(np.full(5, np.nan), np.zeros(5))


def test_integrated_estimator(modules):
    sensor = modules[0].Sensor("clean", 19, True)
    x = np.ones(6)
    for dt in (0.002, 0.005, 0.003, 0.005):
        assert sensor.integrate(0.0, x, 0.5 * x, dt) == 0.0
    assert sensor.integrate(0.0, x, 0.5 * x, 0.005) == pytest.approx(0.175)
    assert not sensor.window.any()


def test_split_and_bootstrap(modules):
    _, sac = modules
    assert not {q[:3] for q in sac.tasks(False)} & {q[:3] for q in sac.tasks(True)}
    data = dict(obs=np.ones((3, sac.DIM), np.float32), action=np.zeros((3, 5)), reward=np.zeros(3))
    batch = sac.batch(data, 11)
    assert batch["terminated"].tolist() == [False, False, True]
    assert not batch["truncated"].any()
    np.testing.assert_allclose(batch["next_obs"][-1], 0)
    np.testing.assert_allclose(batch["next_obs"][:-1], 1)


def test_trial_audit(modules):
    run, sac = modules
    rows = table("payload.csv")
    jobs = json.loads((DATA.parent / "go2_z1_b92f2h1_2026-12-18/config.json").read_text())["jobs"]
    for mode in (
        "boundary",
        "robust",
        "filtered",
        "moment",
        "paired",
        "station",
        "recover",
        "fast",
        "transfer",
        "window",
        "integral",
        "rapid",
    ):
        trials = run.design(mode, jobs, DATA)
        assert (
            len({out for _, _, out in trials})
            == len([r for r in rows if r["group"] == mode])
            == len(trials)
        )
    cases = [
        r
        for r in rows
        if r["group"] == "station" and r["x_mm"] == "-120" and r["reach_mm"] == "230"
    ]
    assert len(cases) == 2 and all(float(r["margin"]) >= 3 and r["ok"] == "True" for r in cases)
    policies = table("policy.csv")
    for i in range(len(sac.tasks(True))):
        group = [r for r in policies if r["index"] == str(i) and not r["mode"].startswith("train")]
        assert sorted(r["mode"] for r in group) == ["fixed", "rule", "sac"]
        assert (
            len(
                {
                    (r["h"], r["radius"], r["bearing"], r["kg"], r["seed"], r["kind"], r["grams"])
                    for r in group
                }
            )
            == 1
        )
    assert sum(int(r["steps"]) for r in policies if r["mode"].startswith("train")) == 384
    with np.load(DATA / "actor.npz") as actor:
        assert actor["0.weight"].shape == (256, sac.DIM)
        assert actor["4.weight"].shape == (10, 256)
