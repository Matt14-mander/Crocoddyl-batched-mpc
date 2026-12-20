"""Offline native RTX replay of measured N6 poses, without physics integration."""

import argparse
import os
from pathlib import Path

import numpy as np

OUT = Path("docs/benchmarks/go2_l3n6_2026-12-20/replays")
SHOTS = {"repair": [0, 1], "crawl": [0], "diagonal": [2], "switch": [5], "fleet": list(range(8))}
LEGS = ["FL", "FR", "RL", "RR"]


def pack(args):
    import torch

    out = {}
    for name in ("control", "extended", "free"):
        src = args.free if name == "free" else args.a / f"{name}.motion.pt"
        d = torch.load(src, map_location="cpu", weights_only=True)
        if name == "free":
            out.update({k: d[k].numpy() for k in ("x", "loads", "data")})
        else:
            diag = d["diag"][:, 11]
            n = int((diag[:, 0] == 0).sum())
            assert n > 880 and (diag[:n, 0] == 0).all()
            for k in ("x", "loads", "diag"):
                out[name + k] = d[k][:n, 11].numpy()
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "poses.npz", **out)


def tracks(name):
    with np.load(OUT / "poses.npz") as d:
        if name == "repair":
            return [(d[k + "x"], d[k + "loads"], d[k + "diag"]) for k in ("control", "extended")]
        return list(
            zip(*[d[k][:, SHOTS[name]].swapaxes(0, 1) for k in ("x", "loads", "data")], strict=True)
        )


def render(args):
    import isaaclab.sim as sim
    import isaacsim.core.utils.prims as prims
    import omni.replicator.core as rep
    import torch
    from isaaclab.assets import Articulation
    from isaaclab_assets.robots.unitree import UNITREE_GO2_CFG
    from PIL import Image
    from pxr import UsdGeom

    ctx = sim.SimulationContext(sim.SimulationCfg(device=args.device, dt=0.005))
    floor = sim.GroundPlaneCfg(color=(0.32, 0.40, 0.48))
    floor.func("/World/Floor", floor)
    sky = sim.DomeLightCfg(intensity=650)
    sky.func("/World/Sky", sky)
    key = sim.DistantLightCfg(intensity=1350)
    key.func("/World/Key", key, orientation=(0.92388, 0.38268, 0.0, 0.0))
    for i in range(8):
        prims.create_prim(f"/World/row_{i}", "Xform")
    robot = Articulation(UNITREE_GO2_CFG.replace(prim_path="/World/row_.*/Robot"))
    cam = "/OmniverseKit_Persp"
    lens = UsdGeom.Camera(ctx.stage.GetPrimAtPath(cam))
    lens.GetFocalLengthAttr().Set(30.0)
    lens.GetHorizontalApertureAttr().Set(36.0)
    rp = rep.create.render_product(cam, (1280, 720))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
    rgb.attach([rp])
    ctx.reset()
    order = [f"{leg}_{j}_joint" for leg in LEGS for j in ("hip", "thigh", "calf")]
    indices = [order.index(j) + 7 for j in robot.joint_names]
    for name in args.shots:
        rows = tracks(name)
        folder = args.cache / ("preview" if args.preview else "") / name
        folder.mkdir(parents=True, exist_ok=True)
        n = max(len(row[0]) for row in rows)
        states = torch.zeros(n, 8, 37)
        states[:, :, 0] = 20
        states[:, :, 6] = 1
        for i, (x, _, _) in enumerate(rows):
            states[:, i] = torch.as_tensor(x[np.minimum(np.arange(n), len(x) - 1)])
            if name == "repair":
                states[:, i, 0] += (i - 0.5) * 1.17
            if name == "fleet":
                states[:, i, 0] += (i % 4 - 1.5) * 0.99
                states[:, i, 1] += (0.5 - i // 4) * 1.12
        dx = {"repair": 0.05, "fleet": 0.04}.get(name, 0.03)
        eye = {"repair": (dx, -1.42, 0.68), "fleet": (dx, -2.00, 1.98)}.get(
            name, (0.36, -0.78, 0.47)
        )
        ctx.set_camera_view(eye, (dx, 0.0, 0.20))
        states = states.to(args.device)
        states[:, :, 2] += 0.022
        roots = states[:, :, [0, 1, 2, 6, 3, 4, 5]].contiguous()
        joints = states[:, :, indices].contiguous()
        ticks = [0, 80, n - 1] if args.preview else range(0, n, 2)
        for t in ticks:
            robot.write_root_pose_to_sim(roots[t])
            robot.write_joint_state_to_sim(joints[t], torch.zeros_like(joints[t]))
            for _ in range(15 if t == 0 else 1):
                ctx.render()
            frame = np.asarray(rgb.get_data())
            assert frame.shape[:2] == (720, 1280), frame.shape
            Image.fromarray(frame[:, :, :3]).save(folder / f"{t:04d}.png", compress_level=1)
            if t % 100 == 0:
                print(name, t, n, flush=True)
    rgb.detach()
    rp.destroy()
    print("RTX complete", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pack", action="store_true")
    p.add_argument("--a", type=Path, default=Path("artifacts/n6"))
    p.add_argument("--free", type=Path, default=Path("artifacts/n6video/free.motion.pt"))
    p.add_argument("--cache", type=Path, default=Path("artifacts/n6video/frames"))
    p.add_argument("--preview", action="store_true")
    p.add_argument(
        "--fast-exit",
        action="store_true",
        help="Skip Kit teardown after all PNGs are written if shutdown hangs.",
    )
    p.add_argument("--shots", nargs="+", choices=SHOTS, default=list(SHOTS))
    if p.parse_known_args()[0].pack:
        pack(p.parse_args())
    else:
        from isaaclab.app import AppLauncher

        AppLauncher.add_app_launcher_args(p)
        opts = p.parse_args()
        app = AppLauncher(opts).app
        try:
            render(opts)
            if opts.fast_exit:
                os._exit(0)
        finally:
            # Synchronous PNG writes are complete. No Replicator writer is queued.
            app.close(wait_for_replicator=False)
