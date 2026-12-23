"""Exercise the pinned upstream target sampler on CPU, without IPC or a simulator."""
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch


def check_targets(src):
    # Only the import dependencies are stubbed. Run the original sampling and twist methods.
    modules = {
        "EigenIPC.PyEigenIPC": SimpleNamespace(VLevel=SimpleNamespace(V1=1)),
        "mpc_hive.utilities.math_utils_torch": SimpleNamespace(world2base_frame=None),
        "aug_mpc_envs.training_envs.twist_tracking_env": SimpleNamespace(TwistTrackingEnv=object),
    }
    with patch.dict(sys.modules, modules):
        scope = runpy.run_path(str(src / "AugMPCEnvs/aug_mpc_envs/training_envs/fake_pos_tracking_env.py"))
    env = scope["FakePosTrackingEnv"].__new__(scope["FakePosTrackingEnv"])
    n = 4096
    torch.manual_seed(4541)
    position = torch.randn(n, 3)
    root = SimpleNamespace(get=lambda **kw: position)
    env._robot_state = SimpleNamespace(root_state=root)
    env._use_gpu = False
    env._env_opts = dict(min_distance=0., max_distance=5., max_dp=5., max_dt=5., use_pof0=False)
    for name in ("_trgt_d", "_trgt_theta", "_dp_norm"):
        setattr(env, name, torch.zeros(n, 1))
    for name in ("_p_delta_w", "_dp_versor", "_p_trgt_w"):
        setattr(env, name, torch.zeros(n, 2))
    env._agent_twist_ref_current_w = torch.zeros(n, 6)
    env._twist_ref_scale = torch.ones(1, 6)
    env._twist_ref_offset = torch.zeros(1, 6)
    env._bernoulli_coeffs_linvel = torch.ones(n, 1)
    env._bernoulli_coeffs_omega = torch.ones(n, 1)
    env._randomize_task_refs()
    goals = env._p_trgt_w.clone()
    refs = env._agent_twist_ref_current_w[:, :2]
    distance = (goals - position[:, :2]).norm(dim=1)
    assert distance.max() <= 5 and abs(distance.mean() - 2.5) < 0.1
    assert torch.allclose(refs, (goals - position[:, :2]) / 5, atol=1e-6)
    selected = torch.arange(n) % 2 == 0
    env._randomize_task_refs(selected)
    assert torch.equal(goals[~selected], env._p_trgt_w[~selected])
    delta = env._p_trgt_w - position[:, :2]
    reversed_count = int(((refs[selected] * delta[selected]).sum(1) < 0).sum())
    env._compute_twist_ref_w()
    assert torch.allclose(refs, delta / 5, atol=1e-6)
    position[:, :2] = env._p_trgt_w
    env._compute_twist_ref_w()
    assert not refs.count_nonzero()
    return dict(targets=n, mean_distance_m=distance.mean().item(),
                max_distance_m=distance.max().item(), selected_resets=n // 2,
                opposite_before_full_update=reversed_count)
