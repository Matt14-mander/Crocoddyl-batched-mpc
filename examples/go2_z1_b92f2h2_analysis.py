"""Offline H2 paired audit. No simulator, solver, or held-out cases needed."""

import json, sys, hashlib, csv
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
H1 = HERE.parent / "docs/benchmarks/go2_z1_b92f2h1_2026-12-18"
ARMS = {"scaled5": 5, "scaled10": 10, "scaled20": 20, "scaled50": 50, "G4": 5}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def stats(x):
    a = np.asarray(x, dtype=float)
    if not np.isfinite(a).all() or a.min() < 0:
        raise ValueError("timing")
    return dict(
        n=len(a),
        mean=float(a.mean()),
        p50=float(np.median(a)),
        p95=float(np.percentile(a, 95)),
        p99=float(np.percentile(a, 99)),
        maximum=float(a.max()),
        over250=int(sum(a > 250)),
        over500=int(sum(a > 500)),
    )


def check(data, name, mode, profile):
    e = data["episode"]
    rows = data["requests"]
    if (e["name"], e["mode"], e["cap"], len(rows)) != (name, mode, ARMS[mode], 16):
        raise ValueError("episode")
    if e["accepted"] != sum(r["accepted"] for r in rows):
        raise ValueError("accepted")
    if bool(e["strict"]) != (
        bool(e["ok"]) and min(e["margin_N"], e["J3_headroom"]) >= 3
    ):
        raise ValueError("strict")
    if e["ok"] and max(e["tcp_mm"], e["hold_mm"]) > 5:
        raise ValueError("tcp")
    for i, r in enumerate(rows, 1):
        if (r["name"], r["mode"], r["cap"], r["seq"], r["t"]) != (
            name,
            mode,
            ARMS[mode],
            i,
            (i - 1) / 2,
        ) or not 1 <= r["iters"] <= ARMS[mode]:
            raise ValueError("request")
        if not 0 < r["solver_ms"] <= r["total_ms"] <= r["wall_ms"] or not 0 < r[
            "cpu_ms"
        ] < float("inf"):
            raise ValueError("clock")
        if r["accepted"] and (r["gap"] > 1e-6 or r["plan_tcp_mm"] > 5 or r["failures"]):
            raise ValueError("gates")
        if r["seed"] == "export_rejected":
            if r["accepted"] or r["phases"]:
                raise ValueError("rejection")
        elif not 0 < sum(r["phases"].values()) <= r["wall_ms"]:
            raise ValueError("phases")
        if ("parts" in r) != profile:
            raise ValueError("mixed")
        if profile:
            p = r["parts"]
            if (
                min(p.values()) < 0
                or abs(sum(p.values()) - r["wall_ms"]) > 1e-6
                or p["box"] != r["solver_ms"]
                or r["calls"]["native"] != 1
            ):
                raise ValueError("accounting")


def breakdown(rows):
    fields = sorted(set().union(*(r["parts"] for r in rows)))
    total = sum(r["wall_ms"] for r in rows)
    out = {}
    for key in fields:
        x = [r["parts"].get(key, 0.0) for r in rows]
        out[key] = dict(
            mean_ms=sum(x) / len(rows),
            share_pct=100 * sum(x) / total,
            calls=(
                sum(r["calls"].get(key, 0) for r in rows)
                if key not in ("box", "reference_and_other")
                else (len(rows) if key == "box" else None)
            ),
        )
    return out


def summarize(episodes, rows):
    worst = max(rows, key=lambda r: r["wall_ms"])
    return dict(
        completed=sum(e["ok"] for e in episodes),
        strict=sum(e["strict"] for e in episodes),
        accepted=sum(r["accepted"] for r in rows),
        early_returns=sum(e["early_returns"] for e in episodes),
        repaired=sum(r["repaired"] for r in rows),
        retained=sum(r["retained"] for r in rows),
        max_tcp_mm=max(e["tcp_mm"] for e in episodes),
        min_margin_N=min(e["margin_N"] for e in episodes),
        min_J3_Nm=min(e["J3_headroom"] for e in episodes),
        mean_iters=float(np.mean([r["iters"] for r in rows])),
        cap_hits=sum(r["iters"] == r["cap"] for r in rows),
        worst=[worst["name"], worst["seq"]],
        preemptions=sum(r["preemptions"] for r in rows),
        **{
            k: stats([r[k] for r in rows])
            for k in ("wall_ms", "cpu_ms", "solver_ms", "total_ms")
        },
        by_group={
            str(d): stats([r["wall_ms"] for r in rows if r["d"] == d])
            for d in [230, 255, 270]
        },
        by_accept={
            str(a): stats(x)
            for a in [0, 1]
            if (x := [r["wall_ms"] for r in rows if r["accepted"] == a])
        },
    )


def build(root):
    cfg = load(root / "protocol.json")
    if (
        cfg["h1"] != sha(H1 / "config.json")
        or cfg["script"] != sha(HERE / "go2_z1_b92f2h2.py")
        or cfg["audit"] != sha(HERE / "go2_z1_b92f2h1_analysis.py")
        or cfg["arms"] != ARMS
        or (cfg["cpu"], cfg["exclusive"], cfg["threads"]) != (6, "6-7", 1)
    ):
        raise ValueError("lock")
    h = load(H1 / "config.json")
    for f, d in h["scripts"].items():
        if sha(HERE / f) != d:
            raise ValueError(f)
    names = cfg["cases"]
    if (
        len(set(names)) != 15
        or len(names) != 15
        or not set(names) <= {c["name"] for c in h["jobs"]}
        or len(set(names) - set(h["wins"])) != 5
    ):
        raise ValueError("cases")
    eps = []
    rows = []
    profile = []
    hashes = {}
    for name in names:
        for mode in ARMS:
            path = root / f"B_{name}_{mode}.json"
            hashes[path.name] = sha(path)
            data = load(path)
            check(data, name, mode, False)
            if mode == "scaled5":
                q0 = data["q0"]
            elif q0 != data["q0"]:
                raise ValueError("initial")
            eps.append(data["episode"])
            rows.extend(data["requests"])
            if name in names[6:9] and mode in ("scaled5", "G4"):
                path = root / f"A_{name}_{mode}.json"
                hashes[path.name] = sha(path)
                a = load(path)
                check(a, name, mode, True)
                for k in ("digest", "episode", "q0"):
                    if a[k] != data[k]:
                        raise ValueError("instrumentation changed " + k)
                profile.extend(a["requests"])
    result = {}
    for m in ARMS:
        group = [r for r in rows if r["mode"] == m]
        s = summarize([e for e in eps if e["mode"] == m], group)
        if m in ("scaled5", "G4"):
            pr = [r for r in profile if r["mode"] == m]
            s["profile"] = breakdown(pr)
            s["profile_wall"] = stats([r["wall_ms"] for r in pr])
            s["matched_wall"] = stats(
                [r["wall_ms"] for r in group if r["name"] in names[6:9]]
            )
        result[m] = s
    return result, eps, rows, profile, hashes


def save(root, out):
    result, eps, rows, profile, hashes = build(root)
    out.mkdir(parents=True, exist_ok=True)
    for name, data in [("summary", result), ("digests", hashes)]:
        (out / (name + ".json")).write_text(json.dumps(data, indent=2, allow_nan=False))
    for name, records in [("episodes", eps), ("requests", rows), ("profile", profile)]:
        flat = []
        for r in records:
            row = {k: v for k, v in r.items() if not isinstance(v, dict)}
            for key in ("parts", "calls", "phases"):
                row.update({key + "_" + k: v for k, v in r.get(key, {}).items()})
            flat.append(row)
        with (out / (name + ".csv")).open("w", newline="") as stream:
            w = csv.DictWriter(
                stream, fieldnames=list(dict.fromkeys(k for r in flat for k in r))
            )
            w.writeheader()
            w.writerows(flat)
    for m, s in result.items():
        print(m, s["completed"], s["accepted"], s["wall_ms"])


if __name__ == "__main__":
    save(Path(sys.argv[1]), Path(sys.argv[1]))
