"""Lock the B9.1 test grid and all reference actions without refitting."""

import csv
import hashlib
import json
from pathlib import Path
from itertools import product

import phase_b82
import phase_b83

HERE = Path(__file__).resolve().parent
ROOT = phase_b83.OLD.parent
REFERENCE = ROOT / "go2_z1_b85_2026-12-17" / "regression" / "config.json"
ARMS = ("fixed", "xyz", "pitch", "both")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def actions(model, d, m, dy):
    x = phase_b82.choose(model, d, m, 0, dy)
    y = phase_b83.lateral(model, dict(d=d, kg=m, dy=dy), x)
    r = 4 if dy > 0 else -4 if dy < 0 else 0
    return dict(
        fixed=[-120, 0, 0, 0, 0],
        xyz=[x, y, 30, 0, 0],
        pitch=[x, y, 30, -6, 0],
        both=[x, y, 30, -6, r],
    )


def design():
    panels = {
        "inside": product((238, 252, 268), (1.6, 2.6, 3.1, 3.4), (0, -45, 45)),
        "reach": product((285,), (2.6, 3.1), (-25, 25, -45, 45)),
        "mass": product((238, 268), (3.7,), (-25, 25, -45, 45)),
        "offset": product((238, 268), (2.6, 3.1), (-70, 70)),
    }
    return [(k, d, m, y) for k, grid in panels.items() for d, m, y in grid]


def freeze():
    prior = read(REFERENCE)
    files = [HERE / k for k in prior["scripts"]]
    for f in files:
        if digest(f) != prior["scripts"][f.name]:
            raise ValueError(f"Modified B8.5 code: {f}")
    weights = phase_b83.OLD / "config.json"
    model = read(weights)["rear"]
    if digest(phase_b82.TRAIN) != model["train_sha"]:
        raise ValueError("B8.1 training archive changed")
    for c in prior["jobs"]:
        a = actions(model, c["d"], c["kg"], c["dy"])
        for arm, old in zip(ARMS[1:], ("zero", "pitch", "both")):
            if a[arm] != c["xy"] + [30] + c["angles"][old]:
                raise ValueError("B8.5 action mismatch")
    datasets = [
        ROOT / "go2_z1_boundary_2026-12-17" / "episodes.csv",
        phase_b82.TRAIN,
        phase_b83.OLD / "episodes.csv",
        ROOT / "go2_z1_b83_2026-12-17" / "calibration.csv",
    ]
    used = set()
    for f in datasets:
        with f.open() as stream:
            used.update(
                float(r.get("d", r.get("distance_mm"))) for r in csv.DictReader(stream)
            )
    used.update(c["d"] for c in prior["jobs"])
    jobs = []
    for i, (panel, d, m, y) in enumerate(design()):
        if d in used:
            raise ValueError("development reach reused")
        order = list(ARMS[i % 4 :] + ARMS[: i % 4])
        jobs.append(
            dict(
                name=f"d{d}_m{m}_y{y}",
                panel=panel,
                d=d,
                kg=m,
                dy=y,
                order=order,
                actions=actions(model, d, m, y),
            )
        )
    if len(set(j["name"] for j in jobs)) != len(jobs) or len(prior["jobs"]) != 75:
        raise ValueError("grid mismatch")
    sources = files + [
        HERE / n
        for n in ("phase_b82.py", "phase_b83.py", "phase_b91.py", "go2_z1_b91.py")
    ]
    return dict(
        protocol={
            k: prior[k]
            for k in (
                "baseline",
                "manifest",
                "settings",
                "versions",
                "model",
                "cap",
                "init",
                "method",
                "latency_s",
            )
        },
        scripts={f.name: digest(f) for f in sources},
        archives={
            f.relative_to(ROOT).as_posix(): digest(f)
            for f in datasets + [REFERENCE, weights]
        },
        rear=model,
        prior_reaches=sorted(used),
        jobs=jobs,
        endpoints=[
            "completed",
            "completed_and_margin_ge_3N",
            "TCP and feet on shared successes",
            "J3 peak utilization and headroom",
            "MPC acceptance and convergence",
        ],
    )


if __name__ == "__main__":
    import sys

    target = Path(sys.argv[1])
    lock = freeze()
    target.mkdir(parents=True)
    path = target / "lock.json"
    path.write_bytes(json.dumps(lock, indent=2, sort_keys=True).encode())
    print(digest(path))
