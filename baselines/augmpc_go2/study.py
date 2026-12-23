"""A1.6–7 no-policy trials. One file per trial, identical 1 ms plant and CLP."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from native import NativeGo2, prepare, schedule, FEET
from plant import Plant, report

TRIALS = {
    "t8": {"mode":"trot","period":8,"swing":6},
    "t10": {"mode":"trot","period":10,"swing":8},
    "t12w7": {"mode":"trot","period":12,"swing":10,"weight":7},
    "t12w8": {"mode":"trot","period":12,"swing":10,"weight":8},
    "t12w9": {"mode":"trot","period":12,"swing":10,"weight":9},
    "t12s6": {"mode":"trot","period":12,"swing":10,"stride":0.06},
    "t12s9": {"mode":"trot","period":12,"swing":10,"stride":0.09},
    "t12s12": {"mode":"trot","period":12,"swing":10,"stride":0.12},
    "t12p": {"mode":"trot","period":12,"swing":10,"kp":60,"kv":1.5},
    "t12fast": {"mode":"trot","period":12,"swing":10,"speed":0.3},
    "t12med": {"mode":"trot","period":12,"swing":10,"speed":0.15},
    "w12w7": {"mode":"walk","period":12,"swing":10,"weight":7},
    "w12s12": {"mode":"walk","period":12,"swing":10,"stride":0.12},
    "walk": {}, "stand": {"mode": "stand", "speed": 0.},
    "mu09": {"mu": .9}, "mu03": {"mu": .3},
    "w12": {"weight": 12.}, "w24": {"weight": 24.},
    "kp80": {"kp": 80.}, "kv3": {"kv": 3.},
    "pd": {"kp": 80., "kv": 3.},
    "s0": {"stride": 0.}, "s5": {"stride": .05}, "s10": {"stride": .10},
    "w8": {"weight": 8.}, "w7": {"weight": 7.},
    "s20": {"stride": .2}, "s25": {"stride": .25},
    "walk12": {"period": 12, "swing": 10},
    "walk14": {"period": 14, "swing": 12},
    "walk17": {"period": 17, "swing": 15},
    "trot12": {"mode": "trot", "period": 12, "swing": 10},
    "trot14": {"mode": "trot", "period": 14, "swing": 12},
    "trot17": {"mode": "trot", "period": 17, "swing": 15},
    "trot_pd": {"mode": "trot", "kp": 80., "kv": 3.},
    "trot": {"mode": "trot"}, "fast": {"speed": .3},
}


for prefix, mode in (("t", "trot"), ("w", "walk")):
    for weight in (10, 12, 14):
        TRIALS[f"{prefix}12w{weight}"] = dict(mode=mode, period=12, swing=10, weight=weight)


def trial(folder, name, ticks=340, mode="walk", speed=.1, kp=40., kv=1.,
          mu=.5, weight=6., stride=None, period=None, swing=20):
    prepare(folder, weight, stride)
    plant = Plant(folder, kp, kv, mu, measure=True)
    start_xy = plant.data.xpos[plant.feet, :2].copy()
    robot = NativeGo2(folder, stride, swing)
    rows, events = [], []
    last = [None]*4
    airborne = [False]*4
    stop = None
    for i in range(ticks):
        requests = schedule(mode, i)
        if period:
            requests = (schedule(mode, 5 + ((i-5)//period)*(23 if mode == "walk" else 22))
                        if i >= 5 and (i-5) % period == 0 else [])
        start = perf_counter()
        robot.step(requests, speed if i >= 5 else 0., plant.data)
        sol = robot.ti.solution
        tau = robot.ti.eval_efforts_on_node(1).flatten()
        ms = 1000 * (perf_counter() - start)
        row = plant.advance(dict(q=sol["q"][:, 2], v=sol["v"][:, 2], tau=tau[-12:]))
        row.update(ms=ms, defect=float(np.linalg.norm(tau[:6])), req=requests,
                   planned_dx=float(sol["q"][0, 1]-sol["q"][0, 0]),
                   plan_speed=float(np.mean(sol["v"][0, 1:])))
        for j in range(4):
            if row["z"][j] > .03 and row["normal"][j] < 1:
                airborne[j] = True
            if row["z"][j] < .01 and row["normal"][j] > 5:
                if airborne[j] and last[j] is not None:
                    k = last[j]
                    delta = np.subtract(row["foot_xy"][j], rows[k]["foot_xy"][j])
                    events.append([FEET[j], k, i, *delta])
                airborne[j] = False
                last[j] = i
        rows.append(row)
        if row["defect"] > 10:
            stop = "wrench"
        elif not .18 < row["xyz"][2] < .50 or row["other"]:
            stop = "base/contact"
        if stop:
            break
    measured = {key:sum(r[key] for r in rows)
                for key in ("free_dx", "loaded_dx", "slip_dx", "slip_path", "loaded_s", "planned_dx")}
    drift = (np.asarray(rows[-1]["foot_xy"]) - start_xy).mean(0)[0]
    assert abs(measured["free_dx"] + measured["loaded_dx"] - drift) < 1e-7
    result = dict(**report(rows), **measured, name=name, stop=stop, requested=ticks,
                  relative_dx=drift-rows[-1]["xyz"][0], steps=len(events),
                  mean_step=np.mean([e[3] for e in events]) if events else None,
                  speed=speed, swing=swing, period=period, mode=mode, mu=mu, weight=weight, kp=kp, kv=kv,
                  stride=stride, mean_plan_speed=np.mean([r["plan_speed"] for r in rows]),
                  max_defect=max(r["defect"] for r in rows))
    print("RESULT", name, len(rows), stop, np.round(result["final"], 4), len(events),
          result["mean_step"], measured["loaded_dx"], measured["slip_dx"], flush=True)
    return dict(summary=result, events=events, rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--trials", nargs="+", default=list(TRIALS))
    p.add_argument("--ticks", type=int, default=340)
    args = p.parse_args()
    for name in args.trials:
        data = trial(args.folder, name, args.ticks, **TRIALS[name])
        (args.folder / (name+".json")).write_text(json.dumps(data, allow_nan=False))
