"""Transfer a planar actor into progressively less constrained contact tasks."""
import argparse
from collections import Counter
from pathlib import Path
import json
import subprocess
import torch
from sac3 import configure
from train3 import Env, evaluate


@torch.no_grad()
def transfer(agent,source):
    # Current proprioception + previous action [vx, vy, wz] -> [vx, vy, ..., wz, ...].
    dst=agent.state_dict()
    if source["actor.action_scale"].numel()==10:
        agent.actor.load_state_dict({k[6:]:v for k,v in source.items() if k.startswith("actor.")})
        return
    indices=list(range(44))+[47]
    for key,v in source.items():
        if not key.startswith("actor.") or "action_" in key:
            continue
        w=dst[key]
        if w.shape==v.shape:
            w.copy_(v)
        elif "_fc12.0" in key:
            w.zero_()
            if v.ndim==2:
                w[torch.tensor(indices)[:,None],indices]=v
            else:
                w[indices]=v
        elif "_fc12.2" in key:
            w.zero_()
            w[:,indices]=v
        else:
            w[[0,1,5]]=v


def stage(env,out,mode,steps,source=None,seed=17,run_eval=True):
    out.mkdir(parents=True,exist_ok=True)
    env.obs=torch.tensor(env.exchange(dict(mode=mode))["obs"])
    s=configure(env,Path(".cache/a3_aug/aug_mpc"),seed)
    if source is not None:
        transfer(s._agent,source)
        s._warmstart_vectimesteps=-1
    initial=torch.nn.utils.parameters_to_vector(s._agent.actor.parameters()).detach()
    counts=Counter()
    with (out/"trace.jsonl").open("w") as f:
        for i in range(steps):
            s._vec_transition_counter=i
            with torch.no_grad():
                if not s._collect_transition():
                    raise RuntimeError("collection")
            if i>=16:
                s._update_policy()
                s._update_counter+=1
            for j,r in enumerate(env.info):
                counts["ticks"]+=r["steps"]
                counts["landings"]+=sum(r["feet"])
                counts["progress"]+=r["start"]-r["distance"]
                counts["zero_support_windows"]+=int(r["support"]==0)
                if r["end"]:
                    counts[r["end"]]+=1
                print(json.dumps(dict(i=i,env=j,action=env.actions[j].tolist(),**r),allow_nan=False),file=f)
            if i%16==0:
                f.flush()
    state=s._agent.state_dict()
    delta=(torch.nn.utils.parameters_to_vector(s._agent.actor.parameters()).detach()-initial).norm().item()
    assert 0<delta<float("inf") and all(torch.isfinite(t).all() for t in state.values())
    stats=dict(mode=mode,transitions=2*steps,actor=int(s._n_policy_updates.item()),
               critic=int(s._n_qfun_updates.item()),actor_delta=delta,**counts)
    if run_eval and env.actions_dim()==10:
        stats["eval"]=evaluate(env,s._agent)
    torch.save(state,out/"agent.pt")
    (out/"stats.json").write_text(json.dumps(stats,indent=2,allow_nan=False))
    print(stats,flush=True)
    return state


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--runtime",default="baselines/augmpc_go2/local_a1.sh")
    p.add_argument("--root",type=Path,default=Path("artifacts/a4"))
    p.add_argument("--steps",type=int,default=64)
    args=p.parse_args()
    source=torch.load(args.root/"t3/agent.pt",weights_only=True,map_location="cpu")
    with subprocess.Popen(["wsl.exe","-d","Ubuntu-22.04","-e","bash",args.runtime,"rlworld","10","17"],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,
            encoding="utf-8",errors="replace") as proc:
        try:
            env=Env(proc,10)
            for mode in ("single","diag","guard","free"):
                source=stage(env,args.root/mode,mode,args.steps,source)
        finally:
            proc.stdin.close()
            proc.stdout.read()
    raise SystemExit(proc.returncode)
