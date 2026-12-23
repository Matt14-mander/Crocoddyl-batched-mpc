"""Per-RTI actions, original default scales and optional feedback gates."""
import numpy as np


def horizontal(R):
    x=R[:2,0]
    c,s=x/np.linalg.norm(x)
    return np.array([[c,-s,0],[s,c,0],[0,0,1]])


def world_twist(a,predicted,measured):
    # Base -> MPC horizontal -> controller world (wxyz at the simulator boundary).
    R=horizontal(measured)@horizontal(predicted).T@predicted
    return np.r_[R@(a[:3]*1.5),R@a[3:6]]


def mask(flags):
    return sum(1<<j for j,x in enumerate(flags) if x)


class Gate:
    def __init__(self):
        self.pending=0
        self.stable=0
        self.risky=False
        self.plan=[0]*31
        self.last=-100
        self.reason="raw"

    def apply(self,x,t,mode):
        if mode=="raw":
            self.reason="raw"
            return x
        cmd=np.array(x,dtype=float)
        # Limited curriculum actions have the same velocity envelope as the Go2 pilot.
        if mode.startswith("learn_"):
            cmd[:6]*=[.16,.10/1.5,.025/1.5,.08,.08,.48]
            mode=mode[6:]
        if mode=="open":
            self.reason="open"
            return cmd.tolist()
        if mode not in ("interval","touch","feedback","single","diagonal","pairs","project","land_project","timed_project"):
            raise ValueError(mode)
        flags=cmd[6:].copy()
        cmd[6:]=1.
        ready=t>=5 and t-self.last>=15
        if mode not in ("interval","touch","land_project","timed_project") and self.risky:
            self.reason="solver"
            cmd[:6]=0.
        elif not ready:
            self.reason="clock"
        elif mode not in ("interval","timed_project") and (self.pending or self.stable<2):
            self.reason="landing"
        else:
            self.reason="release"
            if mode=="single":
                cmd[6+flags.argmin()]=-1.
            elif mode=="diagonal":
                pair=[0,3] if flags[0]+flags[3]<flags[1]+flags[2] else [1,2]
                cmd[np.array(pair)+6]=-1.
            elif mode.endswith("project"):
                # Preserve a requested subset: never add an unsolicited swing.
                choices=[(0,),(1,),(2,),(3,),(0,3),(1,2)]
                feasible=[q for q in choices if all(flags[j]<=0 for j in q)]
                if feasible:
                    chosen=min(feasible,key=lambda q:sum(flags[j] for j in q))
                    cmd[np.array(chosen)+6]=-1.
            elif mode=="pairs":
                for j in flags.argsort()[:2]:
                    if flags[j]<=0:
                        cmd[6+j]=-1.
            else:
                cmd[6:]=flags
            if min(cmd[6:])<=0:
                self.last=t
        return cmd.tolist()

    def observe(self,info,ctrl,force,z,landed):
        data=ctrl["telemetry"]
        if len(data)!=41 or not np.isfinite(data).all():
            raise ValueError("invalid phase telemetry")
        plan=list(map(int,data[:31]))
        accepted=plan[10] & ~self.plan[11]
        self.plan=plan
        self.pending=(self.pending|accepted)&~mask(landed)
        self.stable=self.stable+1 if min(force)>5 and max(z)<.015 else 0
        fz=data[31:35]
        self.risky=ctrl["defect"]>.5 or min(fz)<-1
        info.update(plan=plan,accepted=accepted,pending=self.pending,fz=fz,
                    normal=force.tolist(),height=z.tolist(),twist=data[35:],
                    reason=self.reason,risky=self.risky)
