"""Audit B7 preselected actions and retain complete pairs, including failures."""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import phase_b_rule as rule
from go2_z1_boundary import contact, read, write


def metrics(folder, bias, cache, name=None):
    key = f"BC_{bias}_shift_5"
    r = read(folder / (key + ".json"))
    if (r["method"], r["init"], r["mm"], r["cap"]) != ("BC", "shift", bias, 5):
        raise ValueError("unexpected intervention")
    if len(r["plans"]) != r["requests"]:
        raise ValueError("missing requests")
    name = name or folder.parent.name + "/" + folder.name
    f = folder / (key + ".npz")
    if f.exists():
        with np.load(f) as z:
            cache[name] = contact(z)
    c = cache[name]
    margin = c["friction_margin_N"]
    violation = max(0, -margin, 2 - c["min_normal_N"], c["max_normal_N"] - 200)
    np.testing.assert_allclose(violation, r["metrics"]["force_violation"], atol=1e-10)
    peak = 1000 * r["original_task_tcp_peak_m"]
    ok = bool(
        r["passed"]
        and peak <= 5
        and r["integrated_duration_s"] >= 10.4999
        and r["hold_error_mm"] is not None
        and r["hold_error_mm"] <= 5
    )
    if ok != r["complete"]:
        raise ValueError("completion mismatch")
    bad = [p for p in r["plans"] if not p["valid"]]
    return dict(
        ok=int(ok),
        tcp_mm=peak,
        rmse_mm=r["original_task_tcp_rmse_m"] * 1000,
        margin_N=margin,
        accepted=r["accepted"],
        requests=r["requests"],
        converged=sum(p["converged"] for p in r["plans"]),
        iterations=sum(p["iters"] for p in r["plans"]),
        arm_ratio=r["arm_peak"],
        leg_ratio=r["leg_peak"],
        first_invalid_s=bad[0]["t"] if bad else None,
        reason="|".join(bad[0]["failures"]) if bad else "",
        fail="|".join(r["failures"]),
    )


def compare(rows):
    shared = [r for r in rows if r["fixed_ok"] and r["rule_ok"]]
    result = dict(
        n=len(rows),
        both=len(shared),
        rule_only=sum(r["rule_ok"] and not r["fixed_ok"] for r in rows),
        fixed_only=sum(r["fixed_ok"] and not r["rule_ok"] for r in rows),
        neither=sum(not (r["rule_ok"] or r["fixed_ok"]) for r in rows),
        improved=sum(r["rule_tcp_mm"] < r["fixed_tcp_mm"] - 1e-8 for r in shared),
    )
    for policy in ("fixed", "rule"):
        metrics = {}
        for k in ("ok", "requests", "accepted", "converged", "iterations"):
            metrics[k] = sum(r[policy + "_" + k] for r in rows)
        if shared:
            for k in ("tcp_mm", "rmse_mm", "margin_N", "arm_ratio", "leg_ratio", "iterations"):
                metrics["paired_mean_" + k] = float(np.mean([r[policy + "_" + k] for r in shared]))
            metrics["paired_min_N"] = min(r[policy + "_margin_N"] for r in shared)
            metrics["paired_below_3N"] = sum(r[policy + "_margin_N"] < 3 for r in shared)
        result[policy] = metrics
    return result


def build(src, dest):
    cfg = read(src / "config.json")
    fit = rule.fit()
    if fit["train_sha"] != cfg["rule"]["train_sha"]:
        raise ValueError("changed training data")
    np.testing.assert_allclose(fit["weights"], cfg["rule"]["weights"], atol=1e-10)
    cache = read(src / "contact.json") if (src / "contact.json").exists() else {}
    rows = []
    models = {}
    targets = {}
    expected = list(rule.design(fit))
    if len(expected) != len(cfg["jobs"]):
        raise ValueError("incomplete design")
    for job, c in zip(cfg["jobs"], expected):
        if any(c[k] != job[k] for k in c if k != "pred_N"):
            raise ValueError("frozen action changed")
        np.testing.assert_allclose(c["pred_N"], job["pred_N"])
        folder = src / c["name"]
        model = read(folder / "model.json")
        if models.setdefault((c["kg"], c["label"]), model["model"]) != model["model"]:
            raise ValueError("payload mismatch")
        if targets.setdefault(c["d"], model["target"]) != model["target"]:
            raise ValueError("target mismatch")
        row = {k: v for k, v in job.items() if k != "order"}
        for policy, b in (("fixed", -90), ("rule", c["rule"])):
            for k, v in metrics(folder / policy, b, cache).items():
                row[policy + "_" + k] = v
                if policy == "rule" and b == -90 and row["fixed_" + k] != v:
                    raise ValueError("identical input drift")
        rows.append(row)
    if len(set(models.values())) != len(models):
        raise ValueError("model collision")
    summary = {"all": compare(rows), "changed": compare([r for r in rows if r["rule"] != -90])}
    for key in ("label", "d"):
        for v in sorted({r[key] for r in rows}):
            summary[str(v)] = compare([r for r in rows if r[key] == v])
    dest.mkdir(parents=True, exist_ok=True)
    write(dest / "pairs.csv", rows)
    for name, obj in (("contact", cache), ("summary", summary)):
        (dest / (name + ".json")).write_text(json.dumps(obj, indent=2, allow_nan=False))
    if src.resolve() != dest.resolve():
        for f in src.rglob("*.json"):
            if f.name in ("summary.json", "contact.json") or "probe" in f.relative_to(src).parts:
                continue
            out = dest / f.relative_to(src)
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, out)
    return rows, summary


def wider(src, dest, pairs):
    cfg = read(src / "config.json")
    failed = {r["name"] for r in pairs if not r["rule_ok"] and not r["fixed_ok"]}
    if {c["name"] for c in cfg["jobs"]} != failed or cfg["biases"] != [-105, -120]:
        raise ValueError("unexpected post-hoc sample")
    out = dest / "probe"
    out.mkdir(parents=True, exist_ok=True)
    cache = read(src / "contact.json") if (src / "contact.json").exists() else {}
    rows = []
    for c in cfg["jobs"]:
        for b in cfg["biases"]:
            folder = src / c["name"]
            key = f"{c['name']}/{b}"
            row = metrics(folder, b, cache, key)
            rows.append(dict(name=c["name"], bias=b, **row))
    write(out / "probe.csv", rows)
    if src.resolve() != out.resolve():
        for f in src.rglob("*.json"):
            target = out / f.relative_to(src)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, target)
    (out / "contact.json").write_text(json.dumps(cache, indent=2))
    return rows


if __name__ == "__main__":
    pairs, summary = build(Path(sys.argv[1]), Path(sys.argv[2]))
    if len(sys.argv) > 3:
        wider(Path(sys.argv[3]), Path(sys.argv[2]), pairs)
    print(json.dumps(summary["all"], indent=2))
