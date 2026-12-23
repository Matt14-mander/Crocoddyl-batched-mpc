"""A1.8 local PhysX joint torque test. Use Isaac Lab's installed Python."""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

from isaaclab.app import AppLauncher


def receive(process):
    for line in process.stdout:
        if line.startswith("GO2>"):
            return json.loads(line[4:])
        print(line.rstrip(), flush=True)
    raise RuntimeError(f"Horizon pipe closed, code {process.poll()}")


def run(args):
    import omni.kit.app
    omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate(
        'isaacsim.asset.importer.urdf', True)
    import torch
    from isaaclab import sim as sim
    from isaaclab.assets import Articulation, ArticulationCfg
    from isaaclab.actuators import IdealPDActuatorCfg
    from isaaclab.sensors import ContactSensor, ContactSensorCfg
    from isaaclab.utils.math import quat_apply
    from model import generate, FEET
    from metrics import report

    folder = args.out.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    generate(folder, Path(".cache/kyon.yaml"))
    path = folder / "go2.urdf"
    shutil.copyfile(folder / "go2.urdf.xacro", path)
    ctx = sim.SimulationContext(sim.SimulationCfg(dt=.001, device="cpu", render_interval=1000000,
        physics_material=sim.RigidBodyMaterialCfg(static_friction=.5, dynamic_friction=.5)))
    floor = sim.CuboidCfg(size=(20., 20., .2), collision_props=sim.CollisionPropertiesCfg(),
                          physics_material=sim.RigidBodyMaterialCfg(static_friction=.5, dynamic_friction=.5))
    floor.func("/World/Floor", floor, translation=(0., 0., -.1))
    import omni.kit.commands
    ok, config = omni.kit.commands.execute("URDFCreateImportConfig")
    assert ok
    config.set_merge_fixed_joints(True)
    config.set_fix_base(False)
    config.set_make_default_prim(True)
    config.set_create_physics_scene(False)
    config.set_distance_scale(1.)
    usd = str(folder / "go2.usd")
    ok, _ = omni.kit.commands.execute("URDFParseAndImportFile", urdf_path=str(path),
                                      import_config=config, dest_path=usd)
    if not ok:
        raise RuntimeError("URDF import failed")
    spawn = sim.UsdFileCfg(usd_path=usd, activate_contact_sensors=True,
            articulation_props=sim.ArticulationRootPropertiesCfg(enabled_self_collisions=False,
                solver_position_iteration_count=8, solver_velocity_iteration_count=2))
    init = ArticulationCfg.InitialStateCfg(pos=(0., 0., .318797058),
              joint_pos={".*_hip_joint": 0., ".*_thigh_joint": .8, ".*_calf_joint": -1.6})
    actuator = IdealPDActuatorCfg(joint_names_expr=[".*"], stiffness=0., damping=0.,
                                  effort_limit=46., velocity_limit=32.)
    robot = Articulation(ArticulationCfg(prim_path="/World/Go2", spawn=spawn,
                                         init_state=init, actuators={"all": actuator}))
    sensor = ContactSensor(ContactSensorCfg(prim_path="/World/Go2/.*", update_period=0.))
    ctx.reset()
    print("BODIES", robot.body_names, sensor.body_names, robot.joint_names, flush=True)
    contact_names = [f if f in robot.body_names else f.replace("foot", "calf") for f in FEET]
    body = [robot.body_names.index(f) for f in contact_names]
    sensor_ids = [sensor.body_names.index(f) for f in contact_names]
    offsets = torch.tensor([[0.,0.,-.213 if "calf" in f else 0.] for f in contact_names])
    for trial in args.trials:
        if trial not in {"stand", "walk", "trot", "walk12", "trot12", "t12w9", "t12w14", "w12w14"}:
            raise ValueError("Use a validated default impedance and friction preset")
        robot.write_root_pose_to_sim(robot.data.default_root_state[:, :7])
        robot.write_root_velocity_to_sim(robot.data.default_root_state[:, 7:])
        robot.write_joint_state_to_sim(robot.data.default_joint_pos, robot.data.default_joint_vel)
        robot.reset()
        sensor.reset()
        robot.update(.001)
        rows = []
        cmd = ["wsl.exe", "-d", "Ubuntu-22.04", "-e", "bash",
               "baselines/augmpc_go2/local_a1.sh", "worker", trial]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                              encoding="utf-8", errors="replace", bufsize=1) as worker:
            handshake = receive(worker)
            ids = [robot.joint_names.index(j) for j in handshake["joints"]]
            limit = torch.tensor([23.7,23.7,45.43]*4)
            for i in range(args.ticks):
                d = robot.data
                msg = dict(step=i, q=torch.cat((d.root_pos_w[0], d.root_quat_w[0],
                           d.joint_pos[0, ids])).tolist(), v=torch.cat((d.root_lin_vel_b[0],
                           d.root_ang_vel_b[0], d.joint_vel[0, ids])).tolist())
                print(json.dumps(msg, allow_nan=False), file=worker.stdin, flush=True)
                ctrl = receive(worker)
                assert ctrl["step"] == i
                if ctrl["defect"] > 10:
                    print("WRENCH STOP", i, ctrl["defect"], flush=True)
                    break
                q, v, ff = [torch.tensor(ctrl[key]) for key in ("position","velocity","torque")]
                load = torch.zeros(4)
                other = 0
                for _ in range(30):
                    torque = ff + 40*(q-d.joint_pos[0,ids]) + (v-d.joint_vel[0,ids])
                    robot.set_joint_effort_target(torque.clamp(-limit,limit)[None], joint_ids=ids)
                    robot.write_data_to_sim()
                    ctx.step(render=False)
                    robot.update(.001)
                    sensor.update(.001)
                    forces = sensor.data.net_forces_w[0,:,2].clone()
                    load += forces[sensor_ids] / 30
                    forces[sensor_ids] = 0.
                    other += int(forces.abs().max() > 5)
                feet = d.body_pos_w[0,body] + quat_apply(d.body_quat_w[0,body], offsets)
                rows.append(dict(xyz=d.root_pos_w[0].tolist(), normal=load.tolist(),
                      z=(feet[:,2]-.022).tolist(), other=other, defect=ctrl["defect"]))
                if i % 20 == 0:
                    print(trial, i, rows[-1], flush=True)
                if other or not .18 < rows[-1]["xyz"][2] < .5:
                    break
            print("null", file=worker.stdin, flush=True)
            worker.stdout.read()
            if worker.wait() != 0:
                raise RuntimeError("Horizon shutdown")
        summary = report(rows) if rows else {"ticks":0}
        print("ISAAC", trial, summary, flush=True)
        (folder / (trial + ".json")).write_text(json.dumps(dict(summary=summary, rows=rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trials", nargs="+", default=["stand","walk12","trot12"])
    parser.add_argument("--ticks", type=int, default=340)
    args = parser.parse_args()
    app = AppLauncher(headless=True, device="cpu", kit_args="--/app/extensions/registryEnabled=false").app
    try:
        run(args)
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        app.close(wait_for_replicator=False)
