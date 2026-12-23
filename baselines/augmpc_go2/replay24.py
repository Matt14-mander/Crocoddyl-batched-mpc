"""Matched-state A/B replay. Use one parent process and fresh MPCHive workers per pass."""
import argparse
from pathlib import Path
import json
import subprocess
import sys
import time

import numpy as np
from hub import Hub
from loop24 import stats
from mj24 import Simulation
from nav_metrics import targets


def replay(root, n, gen, saved, ticks):
    start=time.perf_counter()
    hub=Hub(root,n,gen)
    startup=time.perf_counter()-start
    sim=Simulation(root,n)
    sim.reset(range(n))
    batches, solves, commands, observed=[],[],[],[]
    try:
        for t in range(ticks+10):
            if saved is None:
                q,v=sim.state(0)
                observed.append((q,v))
            else:
                q,v=saved[t]
            batch=[dict(q=q,v=v,goal=targets()[5].tolist(),epoch=0,step=t) for _ in range(n)]
            reply=hub.step(batch)
            actions=reply["actions"]
            u=np.array([a["u"] for a in actions])
            if not np.allclose(u,u[:1],atol=1.e-5,rtol=0):
                raise RuntimeError("cross-controller mismatch")
            commands.append(u[0])
            if t>=10:
                batches.append(reply["batch_ms"])
                solves.extend(a["ms"] for a in actions)
            if saved is None:
                sim.advance(actions)
        result=dict(n=n,codegen=gen,startup_s=startup,maps=actions[0]["maps"],
                    batch=stats(batches,n),solver=stats(solves,1),batch_ms=batches)
        return result,np.array(commands),observed
    finally:
        hub.close()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--sizes",nargs="+",type=int,default=[1,2,4])
    p.add_argument("--ticks",type=int,default=120)
    p.add_argument("--pass-id",type=int)
    args=p.parse_args()
    root=args.folder.resolve()
    if not list((root/"codegen").glob("*.so")):
        subprocess.run([sys.executable,"-c",
            "from a2 import *; Controller(Path(sys.argv[1]),'trot_av_g6',codegen=True)",str(root)],check=True)
    # Fresh launcher per pass avoids inheriting previous server descriptors.
    if args.pass_id is not None:
        i=args.pass_id
        cache=root/"replay.npz"
        saved=np.load(cache) if i else None
        n=args.sizes[i//2]
        gen=bool((i%2)^((i//2)%2))
        states=None if saved is None else list(zip(saved["q"].tolist(),saved["v"].tolist()))
        r,u,obs=replay(root,n,gen,states,args.ticks)
        if i==0:
            np.savez(cache,q=[q for q,v in obs],v=[v for q,v in obs],u=u)
        ref=u if i==0 else saved["u"]
        r["max_abs_q_v_tau"]=np.max(abs(u-ref).reshape(-1,3,12),axis=(0,2)).tolist()
        (root/"pass.json").write_text(json.dumps(r,allow_nan=False))
        sys.exit(0)
    rows=[]
    for i in range(len(args.sizes)*2):
        subprocess.run([sys.executable, __file__, *sys.argv[1:], "--pass-id", str(i)],check=True)
        r=json.loads((root/"pass.json").read_text())
        rows.append(r)
        print("PROFILE",r["n"],r["codegen"],r["maps"],r["batch"],r["max_abs_q_v_tau"],flush=True)
        ((args.out or root)/"profile.json").write_text(json.dumps(rows,allow_nan=False))
