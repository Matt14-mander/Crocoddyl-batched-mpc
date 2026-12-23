"""Validate serialized paired probes, epoch continuity and online training summaries."""
from pathlib import Path
from collections import Counter
import json
import sys


def read(path):
    return list(map(json.loads,path.read_text(encoding="utf-8-sig").splitlines()))


def audit(root):
    data=read(root/"probe.jsonl")+read(root/"extra.jsonl")
    paired={}
    results={}
    for group in range(9):
        summary=[]
        for j in range(4):
            rows=[r for r in data if r["group"]==group and r["trial"]==j]
            assert len(rows)==16 or rows[-1]["end"]=="failure"
            assert all(r["t"]==k and not r["end"] for k,r in enumerate(rows[:-1]))
            for r in rows:
                raw=r["raw"]
                key=(j,r["t"])
                assert paired.setdefault(key,raw[6:])==raw[6:]
                assert r["sent"][:6]==raw[:6]
                if group not in (5,6):
                    assert raw[:6]==[.5,0,0,0,0,0]
                else:
                    assert paired.setdefault(("velocity",*key),raw[:6])==raw[:6]
            summary.append(dict(ticks=sum(r["steps"] for r in rows),
                support=min(r["support"] for r in rows),max_defect=max(r["defect"] for r in rows),
                causes=rows[-1].get("causes",[]),progress=2-rows[-1]["distance"]))
        results["C"+str(group)]=summary
    for name in ("t3","single","diag","guard","free","bridge/sac","isaac/sac"):
        p=root/name
        if "/" in name and not (p/"stats.json").exists():
            continue
        stats=json.loads((p/"stats.json").read_text())
        rows=read(p/"trace.jsonl")
        assert len(rows)==stats["transitions"] and min(stats["actor"],stats["critic"])>0
        for j in range(2):
            seq=rows[j::2]
            assert all(r["env"]==j and r["i"]==i for i,r in enumerate(seq))
            assert all(a["epoch"]+bool(a["end"])==b["epoch"] for a,b in zip(seq,seq[1:]))
        counts=Counter(r["end"] for r in rows if r["end"])
        assert all(counts[k]==stats.get("episodes",stats).get(k,0) for k in ["failure","limit","goal"])
        stats.update(causes=dict(Counter(c for r in rows for c in r.get("causes",[]))),
            landings=sum(sum(r["feet"]) for r in rows),ticks=sum(r["steps"] for r in rows))
        results[name]=stats
    return results


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1])),indent=2,allow_nan=False))
