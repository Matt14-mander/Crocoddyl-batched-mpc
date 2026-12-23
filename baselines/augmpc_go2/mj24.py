"""MuJoCo closed-loop cluster tests and matched-state solver throughput."""
from pathlib import Path
import argparse
import json
import time
import numpy as np

from plant import Plant
from nav_metrics import rotation
from loop24 import run, stats


class Simulation:
    def __init__(self,folder,n):
        self.folder=folder
        self.plants=[None]*n
        self.shadows=[None]*n

    def reset(self,indices):
        for i in indices:
            self.plants[i]=Plant(self.folder)

    def state(self,i):
        d=self.plants[i].data
        return d.qpos.tolist(),d.qvel.tolist()

    def predict(self,i,q,v,rows,mismatch):
        import mujoco
        if self.shadows[i] is None:
            self.shadows[i]=Plant(self.folder,mu=.4 if mismatch else .5)
        shadow=self.shadows[i]
        d=shadow.data
        mujoco.mj_resetData(shadow.model,d)
        d.qpos[:],d.qvel[:]=q,v
        mujoco.mj_forward(shadow.model,d)
        for row in rows:
            u=row["u"]
            shadow.advance(dict(q=[0]*7+u[:12],v=[0]*6+u[12:24],tau=np.asarray(u[24:])))
        return d.qpos.tolist(),d.qvel.tolist()

    def advance(self,actions):
        rows=[]
        for a,p in zip(actions,self.plants):
            u=a["u"]
            row=p.advance(dict(q=[0]*7+u[:12],v=[0]*6+u[12:24],tau=np.asarray(u[24:])))
            row.update(v=p.data.qvel[:6].tolist(),up=float(rotation(p.data.qpos)[2,2]))
            rows.append(row)
        return rows


if __name__=="__main__":
    from hub import Hub, ensure_codegen
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--persistent",action="store_true")
    p.add_argument("--rounds",type=int,default=2)
    p.add_argument("--reserve",action="store_true")
    p.add_argument("--gen",action="store_true")
    p.add_argument("--ticks",type=int,default=420)
    p.add_argument("--mode",default="sync")
    p.add_argument("--n",type=int,default=2)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    root=args.folder.resolve()
    if args.gen:
        ensure_codegen(root)
    sim=Simulation(root,args.n)
    hub=Hub(root,args.n,args.gen,args.reserve,args.persistent)
    try:
        goals=[(6,5),(5,6)] if args.mode=="sync" and args.n==2 else [(5,) for _ in range(args.n)]
        if args.mode=="sync":
            goals=[tuple((6,5)[(j+i)%2] for j in range(args.rounds)) for i in range(args.n)]
        dest=(args.out or root)/(args.mode+".json")
        dest.parent.mkdir(parents=True,exist_ok=True)
        run(sim,hub.step,dest,args.mode,goals,args.ticks)
    finally:
        hub.close()
