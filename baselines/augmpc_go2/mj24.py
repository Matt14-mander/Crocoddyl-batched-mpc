"""MuJoCo closed-loop cluster tests and matched-state solver throughput."""
from pathlib import Path
import argparse
import json
import time
import numpy as np

from hub import Hub
from plant import Plant
from nav_metrics import rotation
from loop24 import run, stats


class Simulation:
    def __init__(self,folder,n):
        self.folder=folder
        self.plants=[None]*n

    def reset(self,indices):
        for i in indices:
            self.plants[i]=Plant(self.folder)

    def state(self,i):
        d=self.plants[i].data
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
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--reserve",action="store_true")
    p.add_argument("--gen",action="store_true")
    p.add_argument("--ticks",type=int,default=420)
    p.add_argument("--mode",default="sync")
    p.add_argument("--n",type=int,default=2)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    root=args.folder.resolve()
    sim=Simulation(root,args.n)
    hub=Hub(root,args.n,args.gen,args.reserve)
    try:
        goals=[(6,5),(5,6)] if args.mode=="sync" and args.n==2 else [(5,) for _ in range(args.n)]
        dest=(args.out or root)/(args.mode+".json")
        run(sim,hub.step,dest,args.mode,goals,args.ticks)
    finally:
        hub.close()
