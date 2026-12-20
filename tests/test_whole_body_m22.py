import csv
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/benchmarks/go2_z1_m22"


def test_g4_acks_and_recovery():
    with (DATA / "requests.csv").open() as f:
        rows = list(csv.DictReader(f))
    for tag in ("overlap", "fault", "train"):
        for i in range(4):
            block = [r for r in rows if r["tag"] == tag and int(r["i"]) == i]
            assert len(block) == 40
            last = 0
            for seq, r in enumerate(block, 1):
                assert int(r["ack"]) == last
                assert int(r["seq"]) == seq
                assert int(r["epoch"]) == 1 + int(tag == "fault" and i == 0)
                if r["applied"] == "True":
                    assert r["late"] == "False" and r["valid"] == "True"
                    last = seq
            if tag == "fault" and i == 1:
                assert block[10]["injected"] == "True"
                assert block[11]["ack"] == "10" and block[11]["cap"] == "2"
                assert block[11]["applied"] == "True"


def test_mailbox_and_reset(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    from whole_body_m22_bridge import get, put
    from whole_body_m22_sac import Online

    path = tmp_path / "rows.npy"
    with pytest.raises(TimeoutError):
        get(path, 0)
    c = dict(d=270, kg=3.5, dy=0, actions=dict(scaled=[0] * 5))
    agent = Online([c, c], tmp_path)
    rows = np.zeros((2, 77))
    rows[:, :2] = 1
    agent.act(rows)
    put(path, rows)
    np.testing.assert_array_equal(get(path), rows)
    agent.result(rows, np.ones((2, 7)), 40)
    post = rows.copy()
    post[0, 1] = 2
    post[0, 5] = 0.123
    post[1, 1] = 0
    agent.act(post, finish=np.array([True, False]))
    rows[0, :2] = [2, 1]
    rows[1, 1:3] = [2, 1]
    agent.act(rows)
    m = agent.memory
    assert m.size == 2
    assert m.data["identity"][:2].tolist() == [[0, 1, 1], [1, 1, 1]]
    assert m.data["terminated"][:2].tolist() == [True, False]
    assert m.data["next_obs"][0, 13].item() == pytest.approx(0.123)
    assert m.data["next_obs"][:2, -6].tolist() == [0, 1]
    rows[0, 1] = 5
    with pytest.raises(ValueError, match="identity"):
        agent.act(rows)


def test_physx_bridge_model(tmp_path, monkeypatch):
    import xml.etree.ElementTree as ET

    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    monkeypatch.chdir(ROOT)
    from whole_body_m22_isaac import model

    path = tmp_path / "model.urdf"
    model(path)
    xml = ET.parse(path)
    assert len(xml.findall("./joint[@type='revolute']")) == 18
    assert xml.find("./link[@name='z1_tcp']/inertial/mass").get("value") == "3.5"
    assert not xml.findall(".//mesh")


def test_physx_feedback_and_terminal_trace():
    with (DATA / "physx.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 96
    for i in range(4):
        for epoch in (1, 2):
            block = [r for r in rows if int(r["i"]) == i and int(r["epoch"]) == epoch]
            assert [int(r["seq"]) for r in block] == list(range(1, 13))
            assert all(r["accepted"] == "1" and r["terminal"] == "0" for r in block[:-1])
            assert block[-1]["terminal"] == "1" and float(block[-1]["foot_max_mm"]) > 1
