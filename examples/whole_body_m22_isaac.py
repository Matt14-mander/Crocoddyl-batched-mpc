"""CPU PhysX torque-controlled Go2+Z1 bridge to the WSL Hive learner."""

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path


def model(out):
    root = ET.parse("src/crocoddyl_batched_mpc/assets/go2_arm/go2_z1_fixed_gripper.urdf")
    for link in root.findall("link"):
        for element in list(link):
            if element.tag == "visual" or element.find("geometry/mesh") is not None:
                link.remove(element)
    tcp = root.find("./link[@name='z1_tcp']")
    inertial = ET.SubElement(tcp, "inertial")
    ET.SubElement(inertial, "origin", xyz="0 0 0", rpy="0 0 0")
    ET.SubElement(inertial, "mass", value="3.5")
    d = str(3.5 * 0.08**2 / 6)
    ET.SubElement(inertial, "inertia", ixx=d, iyy=d, izz=d, ixy="0", iyz="0", ixz="0")
    root.write(out, encoding="utf-8", xml_declaration=True)


def run(args):
    import isaaclab.sim as sim
    import numpy as np
    import torch
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import Articulation, ArticulationCfg

    from crocoddyl_batched_mpc.models.go2_arm import GO2_ARM_JOINT_NAMES

    out = args.out.resolve()
    n = args.lanes if args.m25 else 4
    out.mkdir(parents=True, exist_ok=True)
    urdf = out / "go2z1.urdf"
    model(urdf)
    ctx = sim.SimulationContext(sim.SimulationCfg(dt=0.002, device="cpu"))
    if args.m23:
        # Same opt-in as Isaac Lab ContactSensor; SimulationContext disables
        # PhysX contact reporting at initialization.
        import carb

        carb.settings.get_settings().set_bool("/physics/disableContactProcessing", False)
    ground = sim.CuboidCfg(
        size=(max(14.0, 2.0 * n + 4), 4.0, 0.1), collision_props=sim.CollisionPropertiesCfg()
    )
    ground.func("/World/ground", ground, translation=(0.0, 0.0, -0.05))
    import omni.kit.app
    import omni.usd

    omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate(
        "isaacsim.asset.importer.urdf", True
    )
    from pxr import UsdGeom

    stage = omni.usd.get_context().get_stage()
    for i in range(n):
        UsdGeom.Xform.Define(stage, f"/World/env_{i}")
    # Use Kit's native 4.5 importer. The Lab 5.x helper calls an unavailable
    # set_merge_fixed_ignore_inertia method in the local 4.5 extension.
    import omni.kit.commands

    _, cfg = omni.kit.commands.execute("URDFCreateImportConfig")
    cfg.set_merge_fixed_joints(True)
    cfg.set_fix_base(False)
    cfg.set_make_default_prim(True)
    cfg.set_create_physics_scene(False)
    cfg.set_import_inertia_tensor(True)
    cfg.set_distance_scale(1.0)
    usd = out / "go2z1.usd"
    ok, _ = omni.kit.commands.execute(
        "URDFParseAndImportFile",
        urdf_path=urdf.as_posix(),
        import_config=cfg,
        dest_path=usd.as_posix(),
    )
    if not ok or not usd.exists():
        raise RuntimeError("URDF import")
    spawn = sim.UsdFileCfg(
        activate_contact_sensors=args.m23,
        usd_path=usd.as_posix(),
        articulation_props=sim.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=2,
        ),
    )
    bot = Articulation(
        ArticulationCfg(
            prim_path="/World/env_.*/Robot",
            spawn=spawn,
            init_state=ArticulationCfg.InitialStateCfg(
                pos=(0.0, 0.0, 0.32),
                joint_pos={
                    ".*_thigh_joint": 0.8,
                    ".*_calf_joint": -1.6,
                    "z1_joint2": 1.1,
                    "z1_joint3": -1.1,
                },
            ),
            actuators={
                "all": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=0.0, damping=0.0)
            },
        )
    )
    ctx.reset()
    print("ARTICULATION", bot.joint_names, bot.num_instances, flush=True)
    idx = [bot.joint_names.index(name) for name in GO2_ARM_JOINT_NAMES]
    assert bot.num_instances == n and len(bot.joint_names) == 18
    if args.m25:
        from whole_body_m22_bridge import get

        x0 = get(out / "initial.npy", 300)
    else:
        x0 = np.load("artifacts/m21_trace/d270_m3.5_y0/inputs.npy")[0]
    q0 = torch.tensor(x0[8:26], dtype=torch.float32)
    u0 = torch.tensor(x0[50:68], dtype=torch.float32)
    offsets = torch.zeros(n, 3)
    offsets[:, 0] = torch.arange(n) * 2.0 - (n - 1)
    # The support sphere is translated -2 mm along the calf frame's x axis.
    # At nominal calf pitch -0.8 rad its centre lies below the foot frame.
    offsets[:, 2] = 0.022 + (0 if args.radius_only else 0.002 * np.sin(0.8))

    def reset(ids):
        roots = bot.data.default_root_state[ids].clone()
        roots[:, :3] = offsets[ids]
        roots[:, 2] += float(x0[3])
        bot.write_root_state_to_sim(roots, env_ids=ids)
        q = bot.data.default_joint_pos[ids].clone()
        q[:, idx] = q0
        bot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=ids)
        bot.reset(ids)
        bot.update(0.002)

    def state():
        data = bot.data
        quat = data.root_quat_w[:, [1, 2, 3, 0]].double()
        quat /= torch.linalg.vector_norm(quat, dim=1, keepdim=True)
        return torch.cat(
            [
                data.root_pos_w - offsets,
                quat,
                data.joint_pos[:, idx],
                data.root_lin_vel_b,
                data.root_ang_vel_b,
                data.joint_vel[:, idx],
            ],
            dim=1,
        ).numpy()

    def tick(u):
        bot.set_joint_effort_target(u, joint_ids=idx)
        bot.write_data_to_sim()
        ctx.step(render=False)
        bot.update(0.002)

    reset(torch.arange(n))
    print("STATE", state()[0], flush=True)
    if args.m23:
        from whole_body_m23 import run as trial

        # Standalone headless process owns shutdown; don't enter Lab's
        # interactive render loop on a timeline STOP.
        if hasattr(ctx, "_disable_app_control_on_stop_handle"):
            ctx._disable_app_control_on_stop_handle = True
        if args.m25:
            from whole_body_m25_plant import run_plant

            run_plant(out, state, tick, reset, bot)
        else:
            trial(out, state, tick, u0, bot)
    elif args.steps:
        from whole_body_m22_bridge import interactive

        interactive(out, args.steps, state, tick, reset, u0)
    else:
        for _ in range(100):
            tick(u0 - 120 * (bot.data.joint_pos[:, idx] - q0) - 4 * bot.data.joint_vel[:, idx])
        print("SMOKE", state()[0], flush=True)


if __name__ == "__main__":
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--radius-only", action="store_true")
    p.add_argument("--m23", action="store_true")
    p.add_argument("--m25", action="store_true")
    p.add_argument("--lanes", type=int, default=4)
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    args.m23 = args.m23 or args.m25
    app = AppLauncher(args).app
    try:
        run(args)
    except BaseException:
        import traceback

        traceback.print_exc()
        raise
    finally:
        # Standalone Kit sometimes blocks after the data are flushed. Emit a
        # traceback and a failing exit status instead of leaving a Kit process.
        import faulthandler

        faulthandler.dump_traceback_later(45, exit=True)
        try:
            app.close(wait_for_replicator=False)
        finally:
            faulthandler.cancel_dump_traceback_later()
