"""Windows CPU SAC with a local WSL Horizon/MPCHive physics process."""
import argparse
from collections import deque, Counter
import json
from pathlib import Path
import subprocess
import torch
from sac3 import configure


class Env:
    def __init__(self,p,dim):
        self.p,self.dim=p,dim
        self.obs=torch.tensor(self.receive()["obs"])

    def receive(self):
        tail=deque(maxlen=16)
        for line in self.p.stdout:
            if line.startswith("GO2>"):
                return json.loads(line[4:])
            tail.append(line)
        raise RuntimeError("".join(tail))

    def exchange(self,data):
        print(json.dumps(data,allow_nan=False),file=self.p.stdin,flush=True)
        return self.receive()

    def step(self,actions):
        self.actions=actions.detach().clone()
        packet=self.exchange(self.actions.tolist())
        self.info=packet["info"]
        self.obs=torch.tensor(packet["obs"])
        self.nxt=torch.tensor(packet["next"])
        self.reward=torch.tensor([[r["reward"]] for r in self.info])
        self.term=torch.tensor([[r["end"] in ("goal","failure")] for r in self.info])
        return True

    def obs_dim(self): return self.obs.shape[1]
    def actions_dim(self): return self.dim
    def get_obs(self,clone=True): return self.obs.clone() if clone else self.obs
    def get_actions(self,clone=False,normalized=True): return self.actions
    def get_rewards(self,clone=False): return self.reward
    def get_next_obs(self,clone=False): return self.nxt
    def get_terminations(self,clone=False): return self.term


@torch.no_grad()
def evaluate(env,agent):
    agent.eval()
    goals=[[.46631882267911157,.18931166495753943],[.4170561582903041,-.641129789953347]]
    env.obs=torch.tensor(env.exchange(dict(goals=goals))["obs"])
    results=[None,None]
    for _ in range(50):
        env.step(agent.get_action(env.obs)[2])
        for i,r in enumerate(env.info):
            if not results[i] and r["end"]:
                results[i]=[r["end"],r["distance"]]
        if all(results):
            break
    agent.train()
    return results


def train(args,env):
    s=configure(env,Path(".cache/a3_aug/aug_mpc"),args.seed)
    out=Path(args.out)
    out.mkdir(exist_ok=True,parents=True)
    agent=s._agent
    def params():
        return torch.nn.utils.parameters_to_vector(agent.parameters()).detach()
    init=params()
    stats=dict(dim=args.dim,seed=args.seed,transitions=args.steps*2,before=evaluate(env,agent))
    env.obs=torch.tensor(env.exchange({})["obs"])
    counts=Counter()
    patterns=Counter()
    feet=[0]*4
    progress=reward=0.
    with (out/"trace.jsonl").open("w") as f:
        for i in range(args.steps):
            s._vec_transition_counter=i
            with torch.no_grad():
                if not s._collect_transition():
                    raise RuntimeError("collection")
            if i>15:
                s._update_policy()
                s._update_counter+=1
            for j,r in enumerate(env.info):
                a=env.actions[j].tolist()
                if args.dim==10:
                    patterns["".join(str(int(x<=0)) for x in a[6:])]+=1
                if r["end"]:
                    counts[r["end"]]+=1
                feet=[x+y for x,y in zip(feet,r["feet"])]
                progress+=r["start"]-r["distance"]
                reward+=r["reward"]
                print(json.dumps(dict(i=i,env=j,action=a,**r),allow_nan=False),file=f)
            if (i+1)%500==0:
                torch.save(agent.state_dict(),out/f"agent_{2*(i+1)}.pt")
            if i%32==0:
                print(i,counts,feet,flush=True)
                f.flush()
    delta=(params()-init).norm().item()
    assert 0<delta<float("inf")
    stats.update(episodes=counts,patterns=patterns,feet=feet,progress=progress,reward=reward,
                 delta=delta,actor=int(s._n_policy_updates.item()),critic=int(s._n_qfun_updates.item()),
                 after=evaluate(env,agent))
    torch.save(agent.state_dict(),out/"agent.pt")
    (out/"stats.json").write_text(json.dumps(stats,indent=2,allow_nan=False))
    print(stats)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--dim",type=int,choices=[3,10],required=True)
    p.add_argument("--steps",type=int,default=256)
    p.add_argument("--seed",type=int,default=17)
    p.add_argument("--out",required=True)
    p.add_argument("--runtime",default="baselines/augmpc_go2/local_a1.sh")
    args=p.parse_args()
    with subprocess.Popen(["wsl.exe","-d","Ubuntu-22.04","-e","bash",args.runtime,"rlworld",
                           str(args.dim),str(args.seed)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace") as proc:
        try:
            train(args,Env(proc,args.dim))
        finally:
            proc.stdin.close()
            proc.stdout.read()
    if proc.returncode:
        raise SystemExit(proc.returncode)
