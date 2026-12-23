"""Matched 30 ms contact probes with the aligned Go2 controller."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import json
import subprocess
import numpy as np
from train3 import Env


@contextmanager
def cluster(runtime,dim="aug",seed=17):
    with subprocess.Popen(["wsl.exe","-d","Ubuntu-22.04","-e","bash",runtime,"rlworld",dim,str(seed)],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,
            encoding="utf-8",errors="replace") as proc:
        try:
            yield Env(proc,10 if dim=="aug" else int(dim))
        finally:
            proc.stdin.close()
            proc.stdout.read()
    if proc.returncode:
        raise RuntimeError(proc.returncode)


def test(env,folder,steps,project=False):
    folder.mkdir(exist_ok=True,parents=True)
    name="project.jsonl" if project else "matched.jsonl"
    with (folder/name).open("w") as f:
        for mode in (["timed_project","land_project","project"] if project else ["raw","interval","touch","feedback","single","diagonal","pairs"]):
            for pair in range(3):
                rng=np.random.default_rng(210+pair)
                tape=rng.uniform(-1,1,(steps,2,10))
                tape[:,:,:6]=[.08,0,0,0,0,0]
                env.exchange(dict(mode=mode,goals=[[2.,0.]]*2))
                done=set()
                for t,x in enumerate(tape):
                    # Inactive peer gets standing commands until both finish.
                    packet=env.exchange([([0.]*6+[1.]*4) if i in done else v.tolist() for i,v in enumerate(x)])
                    for j,r in enumerate(packet["info"]):
                        if j not in done:
                            print(json.dumps(dict(mode=mode,trial=2*pair+j,t=t,raw=x[j].tolist(),**r),allow_nan=False),file=f)
                            if r["end"]:
                                done.add(j)
                    if len(done)==2:
                        break
                f.flush()
                print(mode,pair,t+1,done,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--runtime",default="baselines/augmpc_go2/local_a1.sh")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--ticks",type=int,default=100)
    p.add_argument("--project",action="store_true")
    args=p.parse_args()
    with cluster(args.runtime) as env:
        test(env,args.out,args.ticks,args.project)
