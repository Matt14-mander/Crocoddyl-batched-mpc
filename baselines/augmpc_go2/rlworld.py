"""Two persistent MuJoCo environments. One action spans five RTI solves."""
from pathlib import Path
import sys
import json
import numpy as np
from nav_metrics import rotation


class World:
    def __init__(self,folder,dim,seed,sim=None,hub=None):
        self.dim=dim
        self.rng=np.random.default_rng(seed)
        if sim is None:
            from mj24 import Simulation
            from hub import Hub
            sim=Simulation(folder,2)
            hub=Hub(folder,2,True,persistent=True)
        self.sim,self.hub=sim,hub
        self.gates=None
        self.mode="free"
        self.radius=(.35,1.)
        self.epoch=[-1,-1]
        self.sent=[-1,-1]
        self.step=[0,0]
        self.goal=np.zeros((2,2))
        self.last=np.zeros((2,dim))
        self.loads=np.zeros((2,4))
        self.quiet=[0,0]
        self.lifted=np.zeros((2,4),bool)
        self.reset([0,1])

    def reset(self,ids,goals=None):
        self.sim.reset(ids)
        for i in ids:
            self.epoch[i]=self.sent[i]+1
            self.step[i]=self.quiet[i]=0
            theta=self.rng.uniform(-np.pi,np.pi)
            self.goal[i]=goals[i] if goals is not None else self.rng.uniform(*self.radius)*np.array([np.cos(theta),np.sin(theta)])
            self.last[i].fill(0.)
            self.loads[i].fill(0.)
            self.lifted[i]=False
            if self.gates is not None:
                from contact37 import Gate
                self.gates[i]=Gate()

    def obs(self,i):
        q,v=map(np.asarray,self.sim.state(i))
        R=rotation(q)
        yaw=np.arctan2(R[1,0],R[0,0])
        c,s=np.cos(yaw),np.sin(yaw)
        target=np.array([[c,s],[-s,c]])@(self.goal[i]-q[:2])
        phase=self.step[i]*np.pi/12
        return np.r_[target,R[2,:],q[2],R.T@v[:3],v[3:6],q[7:],v[6:]/15,
                     self.loads[i]/100,np.sin(phase),np.cos(phase),self.last[i]].tolist()

    def convert(self,i,x):
        if self.gates is not None:
            return self.gates[i].apply(x,self.step[i],self.mode)
        if len(x)==3 or self.mode=="free":
            return x
        if self.mode=="fixed":
            return x[:6]
        # A 15-tick interval prevents overlap of 10-tick swing requests.
        flags=np.ones(4)
        if self.step[i]%15==5:
            f=np.asarray(x[6:])
            if self.mode=="spaced":
                flags=np.asarray(f)
            elif self.mode=="alternate":
                flags[[0,3] if self.step[i]//15%2==0 else [1,2]]=-1
            elif self.mode=="single":
                flags[f.argmin()]=-1
            elif self.mode=="diag":
                flags[[0,3] if f[0]+f[3]<f[1]+f[2] else [1,2]]=-1
            elif self.mode=="guard":
                for j in f.argsort()[:2]:
                    if f[j]<=0:
                        flags[j]=-1
            else:
                raise ValueError(self.mode)
        return x[:6]+flags.tolist()

    def advance(self,policy):
        a=np.asarray(policy)
        sent=[self.convert(i,x) for i,x in enumerate(policy)]
        assert a.shape==(2,self.dim)
        end=[None,None]
        old=self.last.copy()
        self.last[:]=a
        info=[dict(goal=self.goal[i].tolist(),epoch=self.epoch[i],steps=0,feet=[0]*4,
                   sent=sent[i],support=4,start=float(np.linalg.norm(self.obs(i)[:2])),defect=0.) for i in range(2)]
        prior=[None,None]
        for _ in range(1 if self.gates is not None else 5):
            batch=[]
            for i in range(2):
                q,v=self.sim.state(i)
                batch.append(dict(q=q,v=v,goal=self.goal[i].tolist(),epoch=self.epoch[i],step=self.step[i],
                                  active=end[i] is None,policy=sent[i]))
            if all(end):
                break
            reply=self.hub.step(batch)
            self.sent=self.epoch.copy()
            ctrl=[r if r is not None else prior[i] for i,r in enumerate(reply["actions"])]
            prior=ctrl
            rows=self.sim.advance(ctrl)
            for i,r in enumerate(rows):
                if end[i]:
                    continue
                self.step[i]+=1
                z=np.array(r["z"])
                f=self.loads[i]=np.asarray(r["normal"])
                self.lifted[i]|=(z>.03)&(f<1)
                landed=self.lifted[i]&(z<.01)&(f>5)
                self.lifted[i]&=~landed
                inf=info[i]
                if self.gates is not None:
                    self.gates[i].observe(inf,ctrl[i],f,z,landed)
                inf["support"]=min(inf["support"],int(sum(f>5)))
                inf["steps"]+=1
                inf["feet"]=(np.array(inf["feet"])+landed).tolist()
                inf["defect"]=max(inf["defect"],ctrl[i]["defect"])
                dist=float(np.linalg.norm(self.goal[i]-r["xyz"][:2]))
                inf["distance"]=dist
                steady=dist<.15 and min(f)>5 and np.linalg.norm(r["v"][:2])<=.04 and abs(r["v"][5])<=.1
                self.quiet[i]=self.quiet[i]+1 if steady else 0
                if r["other"] or r["up"]<.75 or not .18<r["xyz"][2]<.50 or ctrl[i]["defect"]>10:
                    inf["causes"]=[k for k,b in zip(("contact","tilt","height","defect"),
                        (r["other"],r["up"]<.75,not .18<r["xyz"][2]<.50,ctrl[i]["defect"]>10)) if b]
                    end[i]="failure"
                elif self.quiet[i]>=34:
                    end[i]="goal"
                elif self.step[i]>=250:
                    end[i]="limit"
                if end[i]:
                    inf["terminal_obs"]=self.obs(i)
        nxt=[]
        for i,x in enumerate(info):
            x["end"]=end[i]
            x["reward"]=float(30*(x["start"]-x["distance"])-.02*x["distance"]-.01*np.mean((a[i]-old[i])**2)
                              +5*(end[i]=="goal")-3*(end[i]=="failure"))
            nxt.append(x.pop("terminal_obs",None) or self.obs(i))
        reset=[i for i in range(2) if end[i]]
        if reset:
            self.reset(reset)
        return dict(info=info,next=nxt,obs=[self.obs(i) for i in range(2)])


if __name__=="__main__":
    from hub import send, ensure_codegen
    folder=Path(sys.argv[1]).resolve()
    aligned=sys.argv[2]=="aug"
    if aligned:
        import os
        os.environ["GO2_A37_PROFILE"]="aug"
    ensure_codegen(folder)
    world=World(folder,10 if aligned else int(sys.argv[2]),int(sys.argv[3]))
    if aligned:
        from contact37 import Gate
        world.gates=[Gate(),Gate()]
        world.mode="raw"
    try:
        send(dict(obs=[world.obs(i) for i in range(2)]))
        for line in sys.stdin:
            action=json.loads(line)
            if action is None:
                break
            if isinstance(action,dict):
                world.mode=action.get("mode",world.mode)
                world.radius=action.get("radius",world.radius)
                world.reset([0,1],action.get("goals"))
                send(dict(obs=[world.obs(i) for i in range(2)]))
            else:
                send(world.advance(action))
    finally:
        world.hub.close()
