"""Matched per-seed, open-loop reference probes in the online environment."""
import json
import subprocess
from pathlib import Path
import sys
import numpy as np
from train3 import Env


def probe(env,extra=False):
    for label,mode in enumerate(["fixed","single","diag","guard","free","fixed","free","spaced","alternate"]):
        if extra!=(label>=7):
            continue
        for pair in range(2):
            tape=np.random.default_rng(210+pair).uniform(-1,1,(16,2,10))
            if label not in (5,6):
                tape[:,:,:6]=[.5,0,0,0,0,0]
            env.exchange(dict(mode=mode,goals=[[2.,0.]]*2))
            finished=set()
            for t,x in enumerate(tape):
                result=env.exchange(x.tolist())
                for j,r in enumerate(result["info"]):
                    if j not in finished:
                        print(json.dumps(dict(group=label,trial=pair*2+j,t=t,raw=x[j].tolist(),**r)),flush=True)
                        if r["end"]:
                            finished.add(j)
                if len(finished)==2:
                    break


if __name__=="__main__":
    runtime=sys.argv[1] if len(sys.argv)>1 and sys.argv[1]!="--extra" else "baselines/augmpc_go2/local_a1.sh"
    with subprocess.Popen(["wsl.exe","-d","Ubuntu-22.04","-e","bash",runtime,"rlworld","10","17"],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,
            encoding="utf-8",errors="replace") as proc:
        try:
            probe(Env(proc,10),"--extra" in sys.argv)
        finally:
            proc.stdin.close()
            proc.stdout.read()
    sys.exit(proc.returncode)
