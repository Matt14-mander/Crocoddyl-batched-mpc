"""Audit F2-C without importing native solver dependencies."""

import csv, hashlib, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "docs/benchmarks/go2_z1_b92f2c_2026-12-18"
B = ROOT / "docs/benchmarks/go2_z1_b92f2b_2026-12-18"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def test_snapshot_identity():
    lock = json.loads((D / "lock.json").read_text())
    assert digest(B / "lock.json") == lock["bank"]
    assert digest(ROOT / "examples/go2_z1_b92f2c_capture.py") == lock["capture"]
    assert {c["dy"] for c in lock["jobs"]} == {0, -35, 35, -60, 60}
    for c in lock["jobs"]:
        assert (c["d"], c["kg"]) == (270, 3.5)
        name = c["name"]
        pair = []
        for h in ("oracle", "teacher"):
            path = D / f"{h}_{name}.npz"
            assert lock[h][path.name] == digest(path)
            with np.load(path) as data:
                z = dict(data)
            assert z["time"] == 3.5 and z["previous"].shape == (18,)
            assert all(np.isfinite(a).all() for a in z.values())
            with np.load(B / name / "teacher.npz") as bank:
                np.testing.assert_array_equal(z["teacher_x"], bank["xs"][7])
                np.testing.assert_array_equal(z["teacher_u"], bank["us"][7])
            pair.append(z)
        a, b = pair
        np.testing.assert_array_equal(a["teacher_x"][0], a["state"])
        assert {k for k in a if not np.array_equal(a[k], b[k])} == {
            "state",
            "previous",
            "shift_x",
            "shift_u",
        }


def test_grid_and_gates():
    results = rows(D / "results.csv")
    idx = {(r["history"], r["name"], r["cap"], r["mode"]): r for r in results}
    assert len(results) == len(idx) == 100
    old = {
        (r["name"], r["cap"]): r
        for r in rows(B / "requests.csv")
        if r["mode"] == "teacher" and r["seq"] == "8"
    }
    assert len(old) == 10
    for (name, k), base in old.items():
        for h in ("oracle", "teacher"):
            for i in range(5):
                r = idx[h, name, k, f"C{i}"]
                if h == "teacher" and i == 1:
                    assert (
                        r["status"] == "incompatible"
                        and not r["gap"]
                        and float(r["initial_gap"]) > 1e-9
                    )
                    continue
                assert r["status"] == "solved" and 0 < int(r["iters"]) <= int(k)
                if i in (3, 4):
                    assert float(r["seed_gap"]) <= 1e-6
                if r["valid"] == "1":
                    assert not r["failures"] and r["feasible"] == "1"
                    assert float(r["gap"]) <= 1e-6 and float(r["tcp_mm"]) <= 5
                    assert max(float(r["residual"]), float(r["contact"])) <= 1e-7
                    assert float(r["margin_N"]) >= -1e-6
            if h == "oracle":
                for key in ("valid", "gap", "seed_gap", "failures"):
                    assert idx[h, name, k, "C1"][key] == idx[h, name, k, "C2"][key]
        assert (
            abs(float(idx["teacher", name, k, "C2"]["gap"]) - float(base["gap"]))
            < 1e-10
        )
