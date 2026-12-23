"""Audit saved A2.8-A3.2 local trials. Run from repository root."""
import json
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_text())


root=Path("artifacts/a3")
ref=read(root.parent/"a24/sync/sync.json")
sync=read(root/"persist/sync.json")
assert len(sync["episodes"])==12
for e in sync["episodes"]:
    assert e["status"]=="settled"
    base=next(b for b in ref["episodes"] if b["goal"]==e["goal"] and b["env"]==e["env"])
    assert len(base["rows"])==len(e["rows"])
    assert all(r[k]==b[k] for r,b in zip(e["rows"],base["rows"]) for k in ("xyz","u"))
out={"matched":12,"reset_ms":[b["reset_ms"] for b in sync["batches"][1:] if b["reset"]]}
for mode in ("state2","predict","mismatch","async2","async_predict","recover"):
    trial=read(root/"delay"/(mode+".json"))
    b=trial["batches"]
    eps=trial["episodes"]
    assert len(eps)==2
    age=max(r["step"]-r["applied"] for e in eps for r in e["rows"])
    assert age<=1
    missed=[r["frame"] for r in b if r["timed_out"]]
    if mode=="recover":
        assert 75 in missed
        for e in eps:
            assert e["status"]=="settled"
            for t in missed:
                assert e["rows"][t]["applied"]==t-1
                assert e["rows"][t+1]["applied"]==t+1
    out[mode]=dict(results=[[e["status"],e["steps"],e["error"]] for e in eps],
                   mean_xyz_error_m=sum(sum(r["prediction"]) for r in b)/(2*len(b)),
                   median_prep_ms=median(r["preprocess_ms"] for r in b),
                   median_total_ms=median(r["preprocess_ms"]+r["wall_ms"] for r in b),
                   timeouts=missed,max_age=age)
for dim in [3,10]:
    folder=root/f"t{dim}"
    s=read(folder/"stats.json")
    rows=[json.loads(line) for line in (folder/"trace.jsonl").read_text().splitlines()]
    assert len(rows)==s["transitions"] and min(s["actor"],s["critic"])>0
    assert all(len(r["action"])==dim for r in rows)
    for i in range(2):
        seq=rows[i::2]
        assert all(r["env"]==i for r in seq)
        assert all(t["epoch"]==r["epoch"]+bool(r["end"]) for r,t in zip(seq,seq[1:]))
    s["ticks"]=sum(r["steps"] for r in rows)
    s["failures_over_defect_threshold"]=sum(r["end"]=="failure" and r["defect"]>10 for r in rows)
    if dim==10:
        s["requests_by_foot"]=[sum(r["action"][j]<=0 for r in rows) for j in range(6,10)]
    out[str(dim)]=s
print(json.dumps(out,indent=2))
