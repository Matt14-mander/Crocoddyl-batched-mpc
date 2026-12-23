"""A2.4 MPCHive server and per-environment Horizon controllers. WSL CPU only."""
import argparse
import json
import shutil
import sys
import time
import uuid
from pathlib import Path

import multiprocess as mp
import numpy as np
from EigenIPC.PyEigenIPC import StringTensorServer
from EigenIPC.PyEigenIPCExt.wrappers.shared_data_view import SharedTWrapper
from mpc_hive.cluster_client.control_cluster_client import ControlClusterClient
from mpc_hive.cluster_server.control_cluster_server import ControlClusterServer
from mpc_hive.utilities.remote_triggering import RemoteTriggererClnt
from mpc_hive.utilities.shared_data.rhc_data import RobotState, RhcCmds, RhcStatus

from a2 import Controller
from model import FEET

JOINTS = [f[:2]+"_"+j+"_joint" for f in FEET for j in ("hip","thigh","calf")]


def side(ns, n, server):
    x = SharedTWrapper(namespace=ns, basename="NavEpisode", is_server=server,
                       n_rows=n, n_cols=68, safe=True)
    x.run()
    return x


def loaded():
    return len({line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                if "_generated_" in line and ".so" in line})


class Worker:
    def __init__(self, client, idx):
        self.c, self.controller_index = client, idx
        self.folder = client.folder / str(idx)
        self.folder.mkdir(exist_ok=True)
        for f in client.folder.glob("*.xacro"):
            shutil.copy(f, self.folder)
        shutil.copy(client.folder/"tasks.yaml", self.folder)
        if client.gen:
            shutil.copytree(client.folder/"codegen", self.folder/"codegen", dirs_exist_ok=True)
        self.spare = None
        self.reset()
        if client.reserve:
            self.spare = Controller(self.folder, "trot_av_g6", codegen=client.gen)

    def reset(self):
        if self.c.persistent and hasattr(self, "controller"):
            self.controller.reset()
        elif self.spare is None:
            self.controller = Controller(self.folder, "trot_av_g6", codegen=self.c.gen)
        else:
            self.controller, self.spare = self.spare, None
        if list(self.controller.robot.kd.joint_names()[2:]) != JOINTS:
            raise ValueError("joint mapping")
        self.maps = loaded()
        if self.c.gen and not self.maps:
            raise RuntimeError("No generated functions loaded")
        self.next_step = 0

    def this_paths(self):
        return [str(self.folder/"native.yaml")]

    def solve(self):
        c, i = self.c, self.controller_index
        ns = c._namespace
        state = RobotState(namespace=ns, is_server=False, add_root_wrench=True, safe=False)
        action = RhcCmds(namespace=ns, is_server=False, safe=False)
        reset = RhcStatus.ResetFlagView(namespace=ns)
        trigger = RemoteTriggererClnt(namespace=ns)
        meta = side(ns, c.cluster_size, False)
        resources = [state,action,reset,trigger]
        for obj in resources:
            obj.run()
        c.ready[i].set()
        try:
            while trigger.wait(120000):
                meta.synch_all(read=True, retry=True)
                op, epoch, step, gx, gy, delay = meta.get_numpy_mirror()[i,:6]
                if op < 0:
                    trigger.ack()
                    break
                if op == 1:
                    reset.synch_all(read=True, retry=True)
                    if reset.get_numpy_mirror()[i,0]:
                        self.reset()
                        reset.write_retry(False, i, 0)
                    trigger.ack()
                    continue
                if op == 2:
                    trigger.ack()
                    continue
                if step != self.next_step:
                    raise RuntimeError((i,step,self.next_step))
                self.next_step += 1
                state.root_state.synch_all(read=True, retry=True)
                state.jnts_state.synch_all(read=True, retry=True)
                root = state.root_state.get_numpy_mirror()[i]
                j = state.jnts_state.get_numpy_mirror()[i]
                q = np.r_[root[:7],j[:12]].astype(float)
                v = np.r_[root[7:13],j[12:24]].astype(float)
                self.controller.goal = np.array([gx,gy], dtype=float)
                t = time.perf_counter()
                size = int(meta.get_numpy_mirror()[i,16])
                policy = meta.get_numpy_mirror()[i,17:17+size].astype(float) if size else None
                result = self.controller.solve(int(step), q, v, policy)
                ms = (time.perf_counter()-t)*1000
                if delay:
                    time.sleep(delay/1000)
                out = np.zeros((1,48),np.float32)
                out[0,:12],out[0,12:24],out[0,36:] = (result[k] for k in ("position","velocity","torque"))
                action.jnts_state.write_retry(out, i, 0)
                meta.write_retry(np.array([[i,epoch,step,ms,result["defect"],result["stopping"],
                                            *result["cmd"],self.maps]],np.float32),i,6)
                if result["telemetry"]:
                    meta.write_retry(np.array([result["telemetry"]],np.float32),i,27)
                trigger.ack()
        finally:
            for obj in [*resources,meta]:
                obj.close()


class Clients(ControlClusterClient):
    def _generate_controller(self, idx):
        return Worker(self,idx)


class Hub:
    def __init__(self, folder, n, gen, reserve=False, persistent=False):
        ns = "go2_a24_"+uuid.uuid4().hex[:12]
        self.ns = ns
        self.n = n
        self.s = ControlClusterServer(ns,n,.001,.03,JOINTS,4,list(FEET),
                                      use_torch=False,timeout_ms=30000)
        self.s.run()
        self.meta = side(ns,n,True)
        c = self.c = Clients(namespace=ns, cluster_size=n)
        c.persistent = persistent
        c.folder, c.gen, c.reserve = folder, gen, reserve
        c.ready = [mp.get_context("fork").Event() for _ in range(n)]
        c.shared_rhc_files = StringTensorServer(length=n, basename="SharedRhcFilesDropDir",name_space=ns)
        c.shared_rhc_files.run()
        c._spawn_processes()
        for event in c.ready:
            if not event.wait(90):
                raise TimeoutError("worker startup")
        self.s.get_status().registration.get_numpy_mirror()[:] = True
        self.s.get_status().registration.synch_all(read=False,retry=True)
        self.s.activate_controllers(np.arange(n))
        self.epochs = [0]*n

    def step(self, batch):
        if len(batch)!=self.n:
            raise ValueError("batch size")
        t = time.perf_counter()
        s, m = self.s, self.meta.get_numpy_mirror()
        reset = [i for i,r in enumerate(batch) if r["epoch"] != self.epochs[i]]
        if reset:
            for i in reset:
                if batch[i]["epoch"] != self.epochs[i]+1 or batch[i]["step"]!=0:
                    raise ValueError("reset generation")
                self.epochs[i]+=1
            m[:,0] = 1
            self.meta.synch_all(read=False,retry=True)
            if not s.reset_controllers(np.asarray(reset)):
                raise TimeoutError("reset")
            if s.get_status().resets.get_numpy_mirror().any():
                raise RuntimeError("uncleared reset")
        t1 = time.perf_counter()
        state = s.get_state()
        for i,r in enumerate(batch):
            q,v=r["q"],r["v"]
            state.root_state.get_numpy_mirror()[i,:13]=q[:7]+v[:6]
            state.jnts_state.get_numpy_mirror()[i,:24]=q[7:]+v[6:]
            m[i,:6] = [0 if r.get("active",True) else 2,r["epoch"],r["step"],*r["goal"],r.get("delay",0)]
            m[i,6:]=-1
            policy = r.get("policy", [])
            if len(policy) not in (0,3,6,10) or not np.isfinite(policy).all():
                raise ValueError("invalid policy action")
            m[i,16]=len(policy)
            m[i,17:17+len(policy)]=policy
        self.meta.synch_all(read=False,retry=True)
        s.write_robot_state()
        s.pre_trigger()
        s.trigger_solution()
        if not s.wait_for_solution():
            raise TimeoutError("MPCHive ack")
        self.meta.synch_all(read=True,retry=True)
        out = []
        for i,r in enumerate(batch):
            if not r.get("active",True):
                out.append(None)
                continue
            j = s.get_actions().jnts_state.get_numpy_mirror()[i]
            if list(m[i,6:9]) != [i,r["epoch"],r["step"]] or not np.isfinite(j).all():
                raise RuntimeError("stale action")
            out.append(dict(id=i, epoch=r["epoch"],step=r["step"],ms=float(m[i,9]),
                            defect=float(m[i,10]),stopping=bool(m[i,11]),cmd=m[i,12:15].tolist(),
                            telemetry=m[i,27:].tolist() if m[i,27]>=0 else [],
                            maps=int(m[i,15]),u=np.r_[j[:24],j[36:48]].tolist()))
        return dict(actions=out, batch_ms=(time.perf_counter()-t1)*1000,reset_ms=(t1-t)*1000,reset=reset)

    def close(self):
        self.meta.get_numpy_mirror()[:,0]=-1
        self.meta.synch_all(read=False,retry=True)
        self.s.trigger_solution()
        self.s.wait_for_solution()
        for child in self.c._processes:
            child.join(3)
        self.c._terminate()
        self.meta.close()
        self.s.close()
        # EigenIPC may leave named tensors after close. Only unlink this hub's UUID.
        for f in Path("/dev/shm").iterdir():
            if f.name.startswith(self.ns) and f.is_file():
                f.unlink(missing_ok=True)


def ensure_codegen(folder):
    if not list((folder/"codegen").glob("*.so")):
        # Only populate the cache before forking, never compile into a shared directory concurrently.
        import subprocess
        subprocess.run([sys.executable,"-c",
            "from a2 import *; Controller(Path(sys.argv[1]),'trot_av_g6',codegen=True)",str(folder)],check=True)


def send(msg):
    print("GO2>"+json.dumps(msg,allow_nan=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--n",type=int,default=2)
    p.add_argument("--persistent",action="store_true")
    p.add_argument("--reserve",action="store_true")
    p.add_argument("--gen",action="store_true")
    p.add_argument("--aug",action="store_true")
    args=p.parse_args()
    if args.aug:
        import os
        os.environ["GO2_A37_PROFILE"]="aug"
    folder=args.folder.resolve()
    if args.gen:
        ensure_codegen(folder)
    hub=Hub(folder,args.n,args.gen,args.reserve,args.persistent)
    try:
        send(dict(joints=JOINTS,n=args.n))
        for line in sys.stdin:
            msg=json.loads(line)
            if msg is None:
                break
            send(hub.step(msg))
    finally:
        hub.close()
