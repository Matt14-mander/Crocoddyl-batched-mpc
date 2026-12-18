"""H2-C4 offline audit and immutable manifest creation."""

import csv, json, sys
from pathlib import Path
import numpy as np
from go2_z1_b92f2h2_analysis import H1, HERE, load, sha, stats, breakdown

H2 = H1.with_name("go2_z1_b92f2h2_2026-12-18_serial")


def validate(data, c, variant):
    e = data["episode"]
    rows = data["requests"]
    if (e["name"], e["mode"], e["cap"], len(rows)) != (c["name"], variant, 5, 16):
        raise ValueError("identity")
    if (
        not e["ok"]
        or e["accepted"] != 16
        or e["early_returns"]
        or e["failures"]
        or not e["scheduled_return"]
    ):
        raise ValueError("execution")
    if (
        max(e["tcp_mm"], e["hold_mm"]) > 5
        or min(e["all_rad"], e["all_rad_s"], e["all_Nm"], e["margin_N"]) < -1e-5
        or bool(e["strict"]) != (min(e["margin_N"], e["J3_headroom"]) >= 3)
    ):
        raise ValueError("limits")
    if not all(np.isfinite(x) for x in e.values() if isinstance(x, float)):
        raise ValueError("nonfinite")
    previous = None
    for i, r in enumerate(rows, 1):
        d = r["final"]
        if (r["name"], r["mode"], r["seq"], r["t"], r["cached"]) != (
            e["name"],
            variant,
            i,
            (i - 1) / 2,
            i - 1 if i > 1 else None,
        ) or r["prior_margin"] != previous:
            raise ValueError("history")
        full = i > 1 and (variant != "C3" or previous <= 3)
        if (
            r["full"] != full
            or r["selected"] != ("cold" if i == 1 else "G4" if full else "shift")
            or r["build"] != 1
            or r["build_hits"] != int(full)
        ):
            raise ValueError("routing")
        if (variant == "C1" or not full) and (r["node_hits"] or r["eval_hits"]):
            raise ValueError("scope")
        if not (
            r["accepted"]
            and d["valid"]
            and d["feasible"]
            and not d["failures"]
            and 1 <= r["iters"] <= 5
            and d["gap"] <= 1e-6
            and max(d["residual"], d["contact"]) <= 1e-7
            and d["margin_N"] >= -1e-6
            and d["tcp_mm"] <= 5
        ):
            raise ValueError("gates")
        if not 0 < r["solver_ms"] <= r["total_ms"] <= r["wall_ms"] or not 0 < r[
            "cpu_ms"
        ] < float("inf"):
            raise ValueError("time")
        if variant != "C3":
            if (
                r["calls"]["native"] != 1
                or abs(sum(r["parts"].values()) - r["wall_ms"]) > 1e-6
            ):
                raise ValueError("profiling")
        previous = d["margin_N"]
    if variant != "C3" or not any(r["full"] for r in rows):
        if max(data["max_delta"].values()) > 1e-9:
            raise ValueError("equivalence")


def summary(rows):
    return dict(
        **{
            k: sum(r[k] for r in rows)
            for k in (
                "full",
                "build",
                "build_hits",
                "eval_hits",
                "node_hits",
                "repaired",
                "retained",
                "qp_failed",
                "accepted",
            )
        },
        wall=stats([r["wall_ms"] for r in rows]),
        cpu=stats([r["cpu_ms"] for r in rows]),
        over_budget=[
            [r["name"], r["seq"], r["wall_ms"]] for r in rows if r["wall_ms"] > 250
        ],
    )


def build(root):
    proto = load(root / "protocol.json")
    if (
        proto["script"] != sha(HERE / "go2_z1_b92f2h2c.py")
        or proto["meter"] != sha(HERE / "go2_z1_b92f2h2.py")
        or proto["threshold_N"] != 3
        or proto["h1"] != sha(H1 / "config.json")
    ):
        raise ValueError("lock")
    h = load(H1 / "config.json")
    for f, v in h["scripts"].items():
        if sha(HERE / f) != v:
            raise ValueError(f)
    jobs = {c["name"]: c for c in h["jobs"]}
    if (
        len(jobs) != 75
        or sorted(proto["jobs"]) != sorted(jobs)
        or len(set(proto["subset"])) != 3
    ):
        raise ValueError("grid")
    with (H1 / "episodes.csv").open() as stream:
        old = {r["name"]: r for r in csv.DictReader(stream) if r["mode"] == "G4"}
    selected = load(H2 / "protocol.json")["cases"]
    eps = []
    rows = []
    hashes = {}
    result = {}
    initial = {}
    for variant in ["C1", "C2", "C3"]:
        group = []
        for name in proto["jobs"] if variant == "C3" else proto["subset"]:
            path = root / f"{variant}_{name}.json"
            hashes[path.name] = sha(path)
            data = load(path)
            validate(data, jobs[name], variant)
            if initial.setdefault(name, data["q0"]) != data["q0"]:
                raise ValueError("initial")
            e = data["episode"]
            group.extend(data["requests"])
            if variant == "C3":
                eps.append(
                    dict(
                        **e,
                        full=sum(t["full"] for t in data["requests"]),
                        H1_strict=int(old[name]["strict"]),
                        **{
                            "delta_" + k: e[k] - float(old[name][k])
                            for k in ("tcp_mm", "margin_N", "J3_headroom", "RL", "RR")
                        },
                    )
                )
        result[variant] = summary(group)
        if variant != "C3":
            result[variant]["profile"] = breakdown(group)
        else:
            rows = group
    if any(e["strict"] < e["H1_strict"] for e in eps):
        raise ValueError("strict regression")
    result.update(
        completed=len(eps),
        strict=sum(e["strict"] for e in eps),
        saved=sum(not e["old_ok"] for e in eps),
        matched=summary([r for r in rows if r["name"] in selected]),
        limits={
            k: min(e[k] for e in eps)
            for k in [
                "J3_headroom",
                "all_rad",
                "all_rad_s",
                "all_Nm",
                "FL",
                "FR",
                "RL",
                "RR",
                "margin_N",
            ]
        },
        tcp_mm=max(e["tcp_mm"] for e in eps),
        hold_mm=max(e["hold_mm"] for e in eps),
        max_gap=max(r["final"]["gap"] for r in rows),
        max_residual=max(
            max(r["final"]["residual"], r["final"]["contact"]) for r in rows
        ),
    )
    manifest = dict(
        h1_audit=sha(HERE / "go2_z1_b92f2h1_analysis.py"),
        h1_episodes=sha(H1 / "episodes.csv"),
        h2_protocol=sha(H2 / "protocol.json"),
        protocol=sha(root / "protocol.json"),
        runner=proto["script"],
        audit=sha(Path(__file__)),
        h1=proto["h1"],
        records=hashes,
    )
    return result, eps, rows, manifest


def freeze(root, out):
    result, eps, rows, manifest = build(root)
    out.mkdir(exist_ok=True, parents=True)
    if (out / "freeze.json").exists():
        manifest["outputs"] = {
            f: sha(out / f) for f in ("summary.json", "episodes.csv", "requests.csv")
        }
        if load(out / "freeze.json") != manifest:
            raise ValueError("frozen")
        return result
    for name, data in [("episodes", eps), ("requests", rows)]:
        with (out / (name + ".csv")).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    manifest["outputs"] = {
        f: sha(out / f) for f in ("summary.json", "episodes.csv", "requests.csv")
    }
    path = out / "freeze.json"
    if path.exists() and load(path) != manifest:
        raise ValueError("frozen")
    if not path.exists():
        path.write_text(json.dumps(manifest, indent=2))
    return result


if __name__ == "__main__":
    root = Path(sys.argv[1])
    s = freeze(root, root)
    print(s["C3"], s["matched"], s["limits"], s["strict"])
