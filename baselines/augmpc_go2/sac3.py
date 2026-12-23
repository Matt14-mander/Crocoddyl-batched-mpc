"""Load the pinned AugMPC SAC math on the Windows training host without Linux IPC logging."""
import ast
import hashlib
from pathlib import Path
import math
import time
import torch
from torch import nn, optim
from torch.nn import functional as F
from torch.distributions.normal import Normal

FILES = {
    "utils/nn/layer_utils.py": "e32f49d787ee8e58f39c4c888ddcccecd87f7956573e6a15ee9d9367397abdbb",
    "agents/sactor_critic/sac.py": "5d1c6ed0c70cefb5e3f3db46544bb094498b8820734ddc4cfe404305cf7bd97c",
    "training_algs/sac/sactor_critic_algo.py": "675cf7513dba2ad2f7da1ec1fa4fd5d1bf70239e0e655efacf8c47eda153e9bb",
    "training_algs/sac/sac.py": "50b54b102e979481a3b82ec417eca65d3fc72468e3056c69e7e071ed52d7a04a"
}


class LogType:
    INFO, WARN, EXCEP = range(3)


class Journal:
    @staticmethod
    def log(cls, method, msg, level, **kwargs):
        if level == LogType.EXCEP or kwargs.get("throw_when_excep"):
            raise RuntimeError(msg)
        print(cls, method, msg)


def load(root):
    # Retain entire method bodies, omit upstream environment management and telemetry.
    scope=dict(globals())
    keep={"_sample","_sample_random_actions","_add_experience","_switch_training_mode",
          "_init_agent_optimizers","_init_replay_buffers","_init_alpha_autotuning"}
    for rel, expected in FILES.items():
        p=root/rel
        data=p.read_bytes()
        if hashlib.sha256(data).hexdigest()!=expected:
            raise ValueError((p,hashlib.sha256(data).hexdigest()))
        tree=ast.parse(data)
        out=[]
        for node in tree.body:
            if isinstance(node,ast.ImportFrom) and node.module.startswith(("torch","typing")):
                out.append(node)
            if isinstance(node,(ast.ClassDef,ast.FunctionDef)):
                if node.name=="SActorCriticAlgoBase":
                    node.bases=[]
                    node.body=[m for m in node.body if isinstance(m,ast.FunctionDef) and m.name in keep]
                out.append(node)
        tree.body=out
        exec(compile(tree,str(p),"exec"),scope)
    return scope["SAC"],scope["SACAgent"]


def configure(env, root, seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    SAC, Agent=load(root)
    alg=SAC.__new__(SAC)
    a=env.actions_dim()
    alg._env,alg._num_envs,alg._obs_dim,alg._actions_dim=env,2,env.obs_dim(),a
    alg._torch_device,alg._dtype="cpu",torch.float32
    alg._agent=Agent(obs_dim=env.obs_dim(),actions_dim=a,actions_lb=[-1.]*a,
                     actions_ub=[1.]*a,device="cpu",norm_obs=False,
                     layer_width_actor=64,n_hidden_layers_actor=2,
                     layer_width_critic=64,n_hidden_layers_critic=2)
    alg._lr_policy,alg._lr_q=1e-3,5e-4
    alg._policy_freq,alg._trgt_net_freq=2,1
    alg._discount_factor,alg._smoothing_coeff=.99,.01
    alg._alpha_disc=alg._alpha_cont=.2
    alg._autotune=True
    alg._cont_idxs=torch.arange(min(a,6))
    alg._disc_idxs=torch.arange(a-4,a) if a==10 else torch.empty(0,dtype=torch.long)
    alg._target_entropy_disc=-.1*len(alg._disc_idxs)
    alg._target_entropy_cont=-.8*len(alg._cont_idxs)
    alg._resume=alg._debug=alg._validate=alg._use_rnd=alg._replay_bf_full=False
    alg._replay_buffer_size_vec,alg._replay_buffer_size=4096,8192
    alg._batch_size,alg._warmstart_vectimesteps=32,15
    alg._vec_transition_counter=alg._update_counter=alg._log_it_counter=alg._n_expl_envs=0
    alg._random_uniform=torch.empty(2,a)
    for tag in ("policy","qfun","tqfun"):
        setattr(alg,"_n_"+tag+"_updates",torch.zeros(1,dtype=torch.long))
    alg._init_replay_buffers()
    alg._init_agent_optimizers()
    alg._init_alpha_autotuning()
    return alg
