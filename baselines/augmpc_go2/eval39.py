"""Evaluate planar checkpoints on two regression goals and six held-out goals."""
import argparse
import json
from pathlib import Path
import time
import torch
import numpy as np
from probe38 import cluster
from sac3 import configure


@torch.no_grad()
def score(env,agent,goals,mode):
    env.obs=torch.tensor(env.exchange(dict(goals=goals,mode=mode))["obs"])
    result=[None,None]
    feet=[0,0]
    for i in range(250 if env.dim==10 else 50):
        env.step(agent.get_action(env.obs)[2])
        for j,r in enumerate(env.info):
            if result[j] is not None:
                continue
            feet[j]+=sum(r["feet"])
            if r["end"]:
                result[j]=dict(goal=goals[j],end=r["end"],error=r["distance"],feet=feet[j])
        if all(result):
            return result
    raise RuntimeError("missing terminal")


def goals():
    rng=np.random.default_rng(7901)
    theta=rng.uniform(-np.pi,np.pi,6)
    return (rng.uniform(.35,1,(6,1))*np.column_stack((np.cos(theta),np.sin(theta)))).tolist()


def actor(env,state):
    agent=configure(env,Path(".cache/a3_aug/aug_mpc"),17)._agent
    agent.actor.load_state_dict({k[6:]:v for k,v in state.items() if k.startswith("actor.")})
    agent.eval()
    return agent


def held(env,agent,mode):
    g=goals()
    rows=sum((score(env,agent,g[i:i+2],mode) for i in range(0,len(g),2)),[])
    passed=sum(r["end"]=="goal" for r in rows)>=4 and all(r["end"]!="failure" for r in rows)
    return dict(held=rows,passed=passed)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--runtime",default="baselines/augmpc_go2/local_a1.sh")
    p.add_argument("--root",type=Path,default=Path("artifacts/a5"))
    p.add_argument("--wait",type=int,default=0)
    a=p.parse_args()
    with cluster(a.runtime,"3") as env:
        end=time.monotonic()+a.wait
        fixed=[[.46631882267911157,.18931166495753943],[.4170561582903041,-.641129789953347]]
        results={}
        for n in range(1000,10001,1000):
            path=a.root/"t3"/f"agent_{n}.pt"
            while not path.exists() and time.monotonic()<end:
                time.sleep(1)
            time.sleep(.25)
            policy=actor(env,torch.load(path,map_location="cpu",weights_only=True))
            results[n]=score(env,policy,fixed,"fixed")
            print(n,results[n],flush=True)
            (a.root/"curve.json").write_text(json.dumps(results,indent=2))
        h=held(env,policy,"fixed")
        (a.root/"planar_gate.json").write_text(json.dumps(h,indent=2))
        print(h)
