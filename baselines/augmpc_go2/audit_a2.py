"""Verify A1 regression, score paired predictions and audit stopped navigation."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from nav_metrics import settled, targets


FROZEN = {
    "t12w14": "e250a6f8c26ccf36de78e7690cdd9ab4dd064a9ea9c133f8d25595f0f5a04693",
    "w12w14": "136ff636a38fe315b9ec8a49fd7939b52068b9755ab201ea92087aa72a124a6d",
    "sim6/t12w14": "bb713ce11d6bd1f1be55052d3a0f7c6923bbbbcf664c9e5e91a397560e0b8be5",
    "sim6/w12w14": "db1071c1035eafdb60c8d2094355fbffb37d87a980a77fdd7773d12ea99c666a",
}


def freeze(old, new):
    for key, expected in FROZEN.items():
        file = old / (key+".json")
        assert hashlib.sha256(file.read_bytes()).hexdigest() == expected, key
        if "/" not in key:
            a, b = (json.loads(f.read_text()) for f in (file, new / file.name))
            for item in (a,b):
                assert len(item["rows"]) == 340
                for row in item["rows"]:
                    row.pop("ms")
            assert a == b, key


def score(path):
    d = json.loads(path.read_text())
    rows, s = d["rows"], d["summary"]
    assert len(rows) == s["ticks"]
    if not rows:
        return dict(ticks=0, stop=s.get("stop"), success=False)
    assert all(r["step"] == i for i,r in enumerate(rows))
    def field(k):
        return np.asarray([r[k] for r in rows])
    p, v = field("xyz")[:,:2], field("v")
    dx = field("dx")[:,:2]
    def rms(x):
        return float(np.sqrt(np.mean(np.sum(x*x,axis=1))))
    err = dx - np.diff(p, axis=0, prepend=[[0.,0.]])
    result = dict(ticks=len(rows), end=p[-1].tolist(), yaw=float(np.unwrap(field("yaw"))[-1]),
                  cycles=s["cycles"], nonfoot=s["nonfoot"], min_z=s["min_z"],
                  pred_sum=dx.sum(0).tolist(), delta_rmse=rms(err),
                  absolute_rmse=rms(field("pred")[:,:2]-p),
                  velocity_rmse=rms(field("pv")[:,:2]-v[:,:2]),
                  stop=s.get("stop", "physical" if s["nonfoot"] else "budget"))
    task = path.stem.split("_")[-1]
    goal = s.get("goal")
    if goal is not None:
        goal = np.asarray(goal)
        if task.startswith("g"):
            np.testing.assert_allclose(goal, targets(s.get("seed", 4541))[int(task[1:])])
        distance = np.linalg.norm(goal-p, axis=1)
        assert np.linalg.norm(goal) <= 5.000001
        result.update(seed=s.get("seed",4541), goal=goal.tolist(), distance=float(np.linalg.norm(goal)),
                      error=float(distance[-1]), closest=float(distance.min()),
                      success=bool(settled(rows, goal) and not s["nonfoot"] and s["stop"]=="settled"))
    elif task != "ref":
        result.update(settled=bool(settled(rows) and not s["nonfoot"] and len(rows)==240),
                      mean_v=v[48:150][:,[0,1,5]].mean(0).tolist() if len(rows)>=150 else None)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--a1", type=Path)
    args = parser.parse_args()
    if args.a1:
        freeze(args.a1, args.folder / "frozen")
        if (args.folder / "post").exists():
            freeze(args.a1, args.folder / "post")
    results = {}
    for folder in sorted(args.folder.iterdir()):
        if folder.is_dir() and folder.name not in ("frozen","post","nav0","nav1","nav2"):
            for f in sorted(folder.glob("*.json")):
                key = folder.name+"/"+f.stem
                results[key] = score(f)
    print(len(results), "runs")
    (args.folder / "a2_results.json").write_bytes((json.dumps(results, indent=2, allow_nan=False)+"\n").encode())
