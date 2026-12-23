"""Local SAC adapter shared by Isaac CPU PhysX and the Windows bridge check."""
from types import SimpleNamespace
from pathlib import Path
from rlworld import World
from train3 import Env
from curriculum35 import stage


class LocalEnv(Env):
    def __init__(self,folder,plant,solve,aug=False):
        self.dim=10 if aug else 3
        self.world=World(folder,self.dim,17,sim=plant,hub=SimpleNamespace(step=solve))

        if aug:
            from contact37 import Gate
            self.world.gates=[Gate(),Gate()]

    def exchange(self,data):
        if isinstance(data,dict):
            self.world.mode=data.get("mode",self.world.mode)
            self.world.reset([0,1],data.get("goals"))
            return dict(obs=[self.world.obs(i) for i in range(2)])
        return self.world.advance(data)


def online(folder,plant,solve,steps,aug=False):
    env=LocalEnv(folder,plant,solve,aug)
    stage(env,folder/"sac","learn_project" if aug else "fixed",steps,run_eval=False)
    stand=[0.]*6+[1.]*4 if aug else [0.]*3
    # Synchronize pending automatic resets, then request an isolated reset.
    env.exchange([stand]*2)
    assert not any(env.world.epoch[i]!=env.world.sent[i] for i in range(2))
    epochs=env.world.sent.copy()
    env.world.reset([0])
    env.exchange([stand]*2)
    assert env.world.sent==[epochs[0]+1,epochs[1]]
    print("ONLINE_SAC_RESET",epochs,env.world.sent,flush=True)


if __name__=="__main__":
    # Smoke test the same adapter using the local Isaac Lab Python and MuJoCo.
    import sys
    import subprocess
    import json
    from mj24 import Simulation
    from model import generate
    folder=Path(sys.argv[1]).resolve()
    generate(folder,Path(".cache/kyon.yaml"))
    runtime=sys.argv[2] if len(sys.argv)>2 else "baselines/augmpc_go2/local_a1.sh"
    with subprocess.Popen(["wsl.exe","-d","Ubuntu-22.04","-e","bash",runtime,
                           "hub","--persistent","--gen"],stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,
            encoding="utf-8",errors="replace") as proc:
        def solve(batch):
            print(json.dumps(batch,allow_nan=False),file=proc.stdin,flush=True)
            return bridge.receive()
        try:
            bridge=Env.__new__(Env)
            bridge.p=proc
            assert bridge.receive()["n"]==2
            online(folder,Simulation(folder,2),solve,20)
        finally:
            proc.stdin.close()
            proc.stdout.read()
    sys.exit(proc.returncode)
