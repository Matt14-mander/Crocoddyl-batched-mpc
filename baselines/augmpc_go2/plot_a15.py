"""Summarize the A1.6–8 recording directories without loading either simulator."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def collect(folder):
    return {f.stem: json.loads(f.read_text()) for f in sorted(folder.glob("*.json"))
            if f.stem not in ("a15_results", "cluster")}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mj", type=Path)
    p.add_argument("isaac", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--extra-isaac", type=Path)
    args = p.parse_args()
    mj, sim = collect(args.mj), collect(args.isaac)
    if args.extra_isaac:
        extra = collect(args.extra_isaac)
        assert not sim.keys() & extra.keys()
        sim.update(extra)
    results = {}
    for engine, runs in [("MuJoCo", mj), ("PhysX", sim)]:
        results[engine] = {}
        for name, run in runs.items():
            s = run["summary"]
            assert s["ticks"] == len(run["rows"])
            if engine == "MuJoCo":
                assert np.isclose(s["free_dx"] + s["loaded_dx"] - s["relative_dx"], s["final"][0])
                assert len(run["events"]) == s["steps"]
            if len(run["rows"]) > 38:
                # Skip 5 stand ticks, then take 33-tick sliding windows.
                x = np.array([r["xyz"][0] for r in run["rows"][4:]])
                v = (x[33:] - x[:-33]) / .99
                s["speed_p05_p50_p95"] = np.percentile(v, [5, 50, 95]).tolist()
                s["active_speed"] = (x[-1] - x[0]) / ((len(x)-1)*.03)
            results[engine][name] = s
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "a15_results.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")
    fig, (a,b) = plt.subplots(1, 2, figsize=(12, 4.7), layout="constrained")
    for name, label, color in [("walk","Original Walk","#52637b"), ("walk12","Walk 0.36 s","#b35e04"),
                               ("trot12","Trot 0.36 s","#2570ac"), ("t12w9","Trot 0.36 s, w=9","#047562"),
                               ("t12w14","Trot 0.36 s, w=14","#743aa5")]:
        for source, style in [(mj,"-"), (sim,"--")]:
            if name not in source:
                continue
            x = [0] + [100*r["xyz"][0] for r in source[name]["rows"]]
            a.plot(np.arange(len(x))*.03, x, style, color=color, lw=1.6,
                   label=label if style=="-" else None)
    a.plot([.15,10.2], [0,100.5], ":", color="#999999", label="0.1 m/s command")
    a.set(title="Forward travel   /   solid MuJoCo, dashed PhysX", xlabel="Time (s)", ylabel="Base x (cm)")
    rows = mj["walk"]["rows"]
    for key, label, color in [("free_dx","Light or unloaded foot centers","#047562"),
                              ("loaded_dx","Loaded foot centers","#2570ac"),
                              ("slip_dx","Signed contact slip","#b35e04")]:
        b.plot(np.arange(1,len(rows)+1)*.03, np.cumsum([r[key] for r in rows])*100,
               label=label, color=color, lw=2)
    b.set(title="Original Walk   /   cumulative mean per foot", xlabel="Time (s)", ylabel="Forward displacement (cm)")
    for ax in (a,b):
        ax.grid(axis="y", alpha=.2)
        ax.legend(frameon=False, loc="upper left", fontsize=9)
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(args.out/"go2_a15.png", dpi=155)


if __name__ == "__main__":
    main()
