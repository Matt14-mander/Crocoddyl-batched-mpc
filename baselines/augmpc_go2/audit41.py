"""Recheck action pairing, gate timing, per-node contact insertion and training logs."""
from pathlib import Path
from collections import Counter,defaultdict
import argparse
import json
from statistics import mean
from contact37 import mask


def lines(path):
    return list(map(json.loads,path.read_text().splitlines()))


def contacts(root):
    grouped=defaultdict(lambda:defaultdict(list))
    tape={}
    for path in ("matched.jsonl","project.jsonl"):
        for x in lines(root/path):
            key=(x["trial"],x["t"])
            assert tape.setdefault(key,x["raw"])==x["raw"]
            grouped[x["mode"]][x["trial"]].append(x)
    out={}
    for mode,group in grouped.items():
        assert set(group)==set(range(6))
        for seq in group.values():
            assert len(seq)==100 or seq[-1]["end"]=="failure"
            shifted=[0]*31
            pending=stable=0
            risky=False
            for t,r in enumerate(seq):
                assert r["t"]==t and r["steps"]==1
                requested=mask(a<=0 for a in r["sent"][6:])
                accepted=r["accepted"]
                assert accepted & ~requested==0
                if mode.endswith("project"):
                    assert requested in (0,1,2,4,8,6,9)
                    assert requested & ~mask(a<=0 for a in r["raw"][6:])==0
                if mode not in ("raw","interval","timed_project") and requested:
                    assert not pending and stable>=2
                if mode in ("feedback","single","diagonal","pairs","project") and risky:
                    assert r["reason"]=="solver" and requested==0 and max(map(abs,r["twist"]))==0
                risky=r["defect"]>.5 or min(r["fz"])< -1
                stable=stable+1 if min(r["normal"])>5 and max(r["height"])<.015 else 0
                assert r["risky"]==risky
                pending=(pending|accepted)&~mask(r["feet"])
                assert pending==r["pending"]
                expected=[old | (accepted if 10<=k<20 else 0) for k,old in enumerate(shifted)]
                assert expected==r["plan"],(mode,t,expected,r["plan"])
                shifted=r["plan"][1:]+[0]
        rows=sum(group.values(),[])
        out[mode]=dict(ticks=[len(s) for s in group.values()],
            survived=sum(s[-1]["end"] is None for s in group.values()),
            mean_ticks=mean(map(len,group.values())),
            mean_progress_m=mean(2-s[-1]["distance"] for s in group.values()),
            accepted=sum(r["accepted"].bit_count() for r in rows),
            landings=sum(sum(r["feet"]) for r in rows),zero=sum(not r["support"] for r in rows),
            causes=Counter(c for r in rows for c in r.get("causes",[])),
            decisions=Counter(r["reason"] for r in rows),
            mean_abs_fz_difference=mean(abs(a-b) for r in rows for a,b in zip(r["fz"],r["normal"])))
    assert len(out)==10
    return out


def read_stats(folder):
    stats=json.loads((folder/"stats.json").read_text())
    rows=lines(folder/"trace.jsonl")
    assert len(rows)==stats["transitions"]
    assert min(stats["actor"],stats["critic"])>0
    for i in range(2):
        seq=rows[i::2]
        assert all(r["i"]==j and r["env"]==i for j,r in enumerate(seq))
        assert all(b["epoch"]==a["epoch"]+bool(a["end"]) for a,b in zip(seq,seq[1:]))
    ends=Counter(r["end"] for r in rows if r["end"])
    assert all(ends[k]==stats.get("episodes",stats).get(k,0) for k in ("limit","goal","failure"))
    stats.update(landings=sum(sum(r["feet"]) for r in rows),ticks=sum(r["steps"] for r in rows))
    return stats


def audit(root):
    out=dict(contacts=contacts(root))
    for k in ("isaac","phys10"):
        out[k]=read_stats(root/k/"sac")
        log=(root/(k+".log")).read_text(encoding="utf-8",errors="replace").replace("\x00","")
        assert "ONLINE_SAC_RESET [0, 0] [1, 0]" in log and "A24 DONE" in log
    out["planar"]=read_stats(root/"t3")
    assert out["planar"]["transitions"]==10000
    for k in ("curve","planar_gate","course"):
        out[k]=json.loads((root/(k+".json")).read_text())
    assert len(out["curve"])==10
    assert out["course"]["planar_pass"]==out["planar_gate"]["passed"]
    for j,r in enumerate(out["course"]["stages"]):
        assert read_stats(root/"course"/r["mode"])==r["stats"]
        if j:
            assert out["course"]["stages"][j-1]["exam"]["passed"]
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    print(json.dumps(audit(parser.parse_args().root),indent=2,allow_nan=False))
