"""Numerical comparison with pinned AugMPCEnvs, MPCHive, AugMPC functions."""
import ast
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import torch
import numpy as np
from contact37 import world_twist
from nav_metrics import rotation


def extract(path,digest,names):
    data=Path(path).read_bytes()
    if sha256(data).hexdigest()!=digest:
        raise ValueError(path)
    tree=ast.parse(data)
    tree.body=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name in names]
    assert len(tree.body)==len(names)
    for n in tree.body:
        n.decorator_list=[]
    exec(compile(tree,path,"exec"),globals())


if __name__=="__main__":
    extract(".cache/a5_math.py","28ef769c33e10b53907ebd2df381ccfbf62ba8d8e35d634401bb916387aa0f42",
            ["base2world_frame","w2hor_frame"])
    extract(".cache/a3_aug/aug_mpc/controllers/rhc/horizon_based/utils/math_utils.py",
            "746897afa0d12214e4e8c31eb556ef24cd367226ed12ac2c1cd38ddb65142c2f",["hor2w_frame"])
    extract(".cache/a5_twist.py","795496313d66f823d97218b2880b25a65949bad1810133ab2895a9549a8e6e5e",
            ["_set_rhc_refs"])
    torch.manual_seed(71)
    n=512
    q,r=torch.nn.functional.normalize(torch.randn(2,n,4,dtype=torch.float64),dim=-1)
    a=2*torch.rand(n,10,dtype=q.dtype)-1
    a[0,6:]=0.
    ref=torch.zeros_like(a[:,:6])
    contact=torch.zeros(n,4,dtype=torch.bool)
    root=SimpleNamespace(get=lambda **kw:ref,set=lambda **kw:None)
    refs=SimpleNamespace(rob_refs=SimpleNamespace(root_state=root,contact_pos=root),
        contact_flags=SimpleNamespace(get_torch_mirror=lambda **kw:contact))
    env=SimpleNamespace(_rhc_refs=refs,_use_gpu=False,_actions_map={"contact_flag_start":6},
        _env_opts={"use_prob_based_stepping":False,"step_thresh":0.},_n_contacts=4,
        _rhc_cmds=SimpleNamespace(root_state=SimpleNamespace(get=lambda **kw:q)),
        _rhc_twist_cmd_rhc_world=ref.clone(),_rhc_twist_cmd_rhc_h=ref.clone(),
        get_actual_actions=lambda:a*torch.tensor([1.5]*3+[1.]*7))
    _set_rhc_refs(env)
    expected=np.empty((6,n))
    hor2w_frame(ref.numpy().T,r[:,[1,2,3,0]].numpy().T,expected)
    def rot(x): return rotation([0.]*3+x.tolist())
    actual=np.array([world_twist(x,rot(y),rot(z)) for x,y,z in zip(a.numpy(),q,r)])
    error=abs(actual-expected.T).max()
    assert torch.equal(contact,a[:,6:]>0) and error<1e-10
    print(n,error)
