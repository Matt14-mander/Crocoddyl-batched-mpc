"""Performance-gated actor transfer. A contact-only pilot never promotes navigation."""
from pathlib import Path
import argparse
import json
import torch
from probe38 import cluster
from eval39 import actor,held
from curriculum35 import stage


@torch.no_grad()
def contact_exam(env,agent,mode):
    # Test motion, not merely staying upright. Two forward-facing and two lateral goals.
    results=[]
    for goals in ([[.7,.1],[.7,-.1]],[[.4,.5],[.4,-.5]]):
        env.obs=torch.tensor(env.exchange(dict(goals=goals,mode=mode))["obs"])
        rows=[dict(feet=0,zero=0,progress=0.,end=None,ticks=0) for _ in goals]
        for t in range(100):
            env.step(agent.get_action(env.obs)[2])
            for r,d in zip(rows,env.info):
                if r["end"]:
                    continue
                r["end"]=d["end"]
                r["ticks"]+=1
                r["feet"]+=sum(d["feet"])
                r["progress"]+=d["start"]-d["distance"]
                r["zero"]+=int(d["support"]==0)
            if all(r["end"] for r in rows):
                break
        results.extend(rows)
    passed=all(r["end"]!="failure" and not r["zero"] and r["feet"]>=2 for r in results)
    passed=passed and sum(r["progress"]>.02 for r in results)>=3
    return dict(rows=results,passed=passed)


def run(a):
    nav=json.loads((a.root/"planar_gate.json").read_text())["passed"]
    initial=torch.load(a.root/"t3/agent.pt",map_location="cpu",weights_only=True)
    summary=dict(planar_pass=nav,promoted="fixed" if nav else None,stages=[])
    # If navigation has not qualified, diagnose the contact subtask only.
    with cluster(a.runtime) as env:
        source=initial
        for mode in ["learn_single","learn_diagonal","learn_project","learn_open","raw"]:
            out=a.root/"course"/mode
            state=stage(env,out,mode,a.steps,source,run_eval=False)
            agent=actor(env,state)
            test=contact_exam(env,agent,mode)
            trial=dict(mode=mode,exam=test,stats=json.loads((out/"stats.json").read_text()))
            passed=test["passed"]
            if nav and passed:
                trial["nav"]=held(env,agent,mode)
                passed=trial["nav"]["passed"]
                if passed:
                    summary["promoted"]=mode
            summary["stages"].append(trial)
            (a.root/"course.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
            print(mode,passed,summary["promoted"],flush=True)
            if not passed:
                break
            source=state


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--runtime",default="baselines/augmpc_go2/local_a1.sh")
    p.add_argument("--root",type=Path,default=Path("artifacts/a5"))
    p.add_argument("--steps",type=int,default=256)
    run(p.parse_args())
