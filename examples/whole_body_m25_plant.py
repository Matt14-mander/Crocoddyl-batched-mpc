"""CPU PhysX side. A lane can reset without resetting the timeline or its neighbours."""

import numpy as np
import torch
from whole_body_m22_bridge import limits, put
from whole_body_m23 import read_forces, sensors
from whole_body_m25_task import consume


def change_payload(bot, spec, ids):
    from scipy.spatial.transform import Rotation

    # Merged fixed gripper and TCP share joint 6's link frame with Pinocchio.
    view = bot.root_physx_view
    j = bot.body_names.index("z1_link06")
    # PhysX setters take all links. Preserve the other links' principal moments
    # instead of repeatedly feeding their rotated tensors back as diagonal data.
    others = [i for i in range(len(bot.body_names)) if i != j]
    before = view.get_inertias()[ids][:, others].clone()
    rotations = view.get_coms()[ids][:, others, 3:7].numpy().reshape(-1, 4)
    rot = Rotation.from_quat(rotations).as_matrix()
    local = rot.transpose(0, 2, 1) @ before.numpy().reshape(-1, 3, 3) @ rot
    for field, cols in (("masses", 0), ("coms", slice(1, 8)), ("inertias", slice(8, 17))):
        read = getattr(view, "get_" + field)
        values = read().clone()
        if field == "inertias":
            values[ids[:, None], others] = torch.as_tensor(
                local.reshape(before.shape), dtype=values.dtype
            )
        values[ids, j] = torch.as_tensor(spec[ids.numpy(), cols], dtype=values.dtype)
        getattr(view, "set_" + field)(values, ids)
        check = read()[ids, j]
        expected = values[ids, j]
        if field == "inertias":
            # PhysX 4.5 consumes principal moments and reports the rotated tensor.
            torch.testing.assert_close(read()[ids][:, others], before, rtol=2e-5, atol=2e-6)
            R = Rotation.from_quat(spec[ids.numpy(), 4:8]).as_matrix()
            full = R @ spec[ids.numpy(), 8:17].reshape(-1, 3, 3) @ R.transpose(0, 2, 1)
            expected = torch.as_tensor(full.reshape(-1, 9), dtype=check.dtype)
        print("VERIFY", field, torch.max(abs(check - expected)).item(), flush=True)
        torch.testing.assert_close(check, expected, rtol=2e-5, atol=2e-6)


def run_plant(out, state, tick, reset, bot):
    n = bot.num_instances
    views = sensors(bot)
    kp = torch.tensor([180.0] * 16 + [50.0, 12.0])
    kd = torch.tensor([6.0] * 16 + [1.2, 0.15])
    bound = limits()
    put(out / "ready.npy", np.array([n]))
    k = 0
    while True:
        spec = consume(out / f"reset{k}.npy", 300)
        if not spec.size:
            put(out / "done.npy", np.array([k]))
            return
        ids = torch.tensor(np.flatnonzero(spec[:, 0]), dtype=torch.long)
        if len(ids):
            change_payload(bot, spec[:, 1:], ids)
            reset(ids)
        put(out / f"x{k}.npy", state())
        plans = consume(out / f"y{k}.npy")
        length = plans[:, 0].astype(int)
        xs = torch.from_numpy(plans[:, 1:246].copy()).float().reshape(n, 5, 49)
        us = torch.from_numpy(plans[:, 246:].copy()).float().reshape(n, 4, 18)
        history = []
        actual = state()
        for j in range(int(length.max())):
            m = j // 25
            target = torch.lerp(xs[:, m], xs[:, m + 1], (j % 25) / 25)
            diff = target - torch.from_numpy(actual).float()
            u = (us[:, m] + kp * diff[:, 7:25] + kd * diff[:, 31:]).clamp(-bound, bound)
            u[length <= j] = 0.0
            tick(u)
            actual = state()
            f = np.stack([read_forces(view) for view in views], axis=1)
            history.append(np.column_stack([actual, u.numpy(), f.reshape(n, 12)]))
        put(out / f"z{k}.npy", np.array(history).reshape(-1, n, 79))
        k += 1
