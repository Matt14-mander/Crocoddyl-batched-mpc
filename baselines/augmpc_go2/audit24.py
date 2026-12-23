"""Audit per-environment sequencing and regenerate A2.4–7 results from raw JSON."""
import json
import sys
from pathlib import Path

import numpy as np
from nav_metrics import settled


def peak_diff(left,right,key):
    return float(np.max(np.abs(np.asarray([r[key] for r in left])-np.asarray([r[key] for r in right]))))


def audit(d):
    episodes = {}
    for e in d["episodes"]:
        idx=e["env"], e["epoch"]
        assert idx not in episodes
        episodes[idx]=e
        rows=e["rows"]
        assert rows and len(rows)==e["steps"]
        for step,r in enumerate(rows):
            assert r["step"]==step and r["epoch"]==idx[1]
            assert step-r["applied"] in (0,1)
            assert len(r["u"])==36 and np.isfinite(r["u"]).all()
        if e["status"]=="settled":
            assert settled(rows,np.array(e["goal"]))
            assert all(r["defect"]<=10 and not r["other"] and .18<r["xyz"][2]<.5 and r["up"]>=.75 for r in rows)
    reset_ms=[]
    for b in d["batches"][1:]:
        if b["reset"]:
            reset_ms.append(b["reset_ms"])
            for idx in b["reset"]:
                assert episodes[idx,0]["steps"]==b["frame"]
    results=[]
    for idx,e in sorted(episodes.items()):
        rows=e["rows"]
        results.append(dict(**{k:v for k,v in e.items() if k!="rows"},
                        lagged=sum(r["step"]!=r["applied"] for r in rows),
                        max_defect=max(r["defect"] for r in rows),
                        mapped_libraries=sorted(set(r["maps"] for r in rows))))
    return dict(**d["summary"],reset_ms=reset_ms,episodes=results,
                timeouts=sum(b.get("timed_out",False) for b in d["batches"]),
                overlaps=sum(b["overlap"] for b in d["batches"]))


def main(root):
    report={}
    traces={}
    for path in sorted(root.glob("*/*.json")):
        data=json.loads(path.read_text())
        if "episodes" not in data:
            continue
        key=path.parent.name+"/"+path.stem
        report[key]=audit(data)
        traces[key]={(e["env"],e["epoch"]):e["rows"] for e in data["episodes"]}
    for key in ("sync/sync","reserve/sync"):
        if key in traces:
            pair=traces[key]
            for i in range(2):
                for field in ("xyz","u"):
                    assert peak_diff(pair[i,0],pair[1-i,1],field)==0
                    assert peak_diff(pair[i,0],traces["sync/sync"][i,0],field)==0
    if "raw/sync" in traces and "sync/sync" in traces:
        for idx,rows in traces["raw/sync"].items():
            for field in ("xyz","u"):
                assert peak_diff(rows,traces["sync/sync"][idx],field)<1e-6
    if "phys/sync" in traces:
        runs=traces["phys/sync"]
        for i in range(2):
            assert peak_diff(runs[i,0],runs[1-i,1],"xyz")<.001
    if "delay/inject" in traces and "delay/base" in traces:
        assert peak_diff(traces["delay/base"][1,0],traces["delay/inject"][1,0],"u")==0
    if (root/"profile.json").exists():
        report["replay"]=[]
        for row in json.loads((root/"profile.json").read_text()):
            assert bool(row["maps"])==row["codegen"]
            assert max(row["max_abs_q_v_tau"])<1.e-5
            report["replay"].append({k:v for k,v in row.items() if k!="batch_ms"})
    (root/"a24_results.json").write_bytes((json.dumps(report,indent=2,allow_nan=False)+"\n").encode())
    print("verified",len(traces),"runs")


if __name__=="__main__":
    main(Path(sys.argv[1]))
