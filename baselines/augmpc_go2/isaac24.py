"""A2.4–7 batched Isaac Lab CPU PhysX with WSL MPCHive."""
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
    from loop24 import run as rollout
    from isaacsim.core.utils.prims import create_prim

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
    for i in range(2):
        create_prim(f"/World/Sim_{i}", "Xform")
    robot = Articulation(ArticulationCfg(prim_path="/World/Sim_.*/Go2", spawn=spawn,
                                         init_state=init, actuators={"all": actuator}))
    sensor = ContactSensor(ContactSensorCfg(prim_path="/World/Sim_.*/Go2/.*", update_period=0.))
    ctx.reset()
    print("BODIES", robot.body_names, sensor.body_names, robot.joint_names, flush=True)
    contact_names = [f if f in robot.body_names else f.replace("foot", "calf") for f in FEET]
    body = [robot.body_names.index(f) for f in contact_names]
    sensor_ids = [sensor.body_names.index(f) for f in contact_names]
    offsets = torch.tensor([[0.,0.,-.213 if "calf" in f else 0.] for f in contact_names])
    from nav_metrics import rotation
    origins = torch.tensor([[0.,-3.,0.],[0.,3.,0.]])
    assert robot.num_instances == 2
    cmd = ["wsl.exe","-d","Ubuntu-22.04","-e","bash",
           "baselines/augmpc_go2/local_a1.sh","hub","--n","2"]
    if args.sac_steps:
        cmd.append("--persistent")
        if args.aug:
            cmd.append("--aug")
    if args.reserve:
        cmd.append("--reserve")
    if args.gen:
        cmd.append("--gen")
    with subprocess.Popen(cmd, stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,
                          encoding="utf-8",errors="replace",bufsize=1) as proc:
        hello=receive(proc)
        ids=[robot.joint_names.index(j) for j in hello["joints"]]
        limit=torch.tensor([23.7,23.7,45.43]*4)
        def solve(request):
            print(json.dumps(request,allow_nan=False),file=proc.stdin,flush=True)
            return receive(proc)

        class Plant:
            def reset(self,indices):
                idx=torch.tensor(indices,dtype=torch.long)
                d=robot.data
                pose=d.default_root_state[idx,:7].clone()
                pose[:,:3]+=origins[idx]
                robot.write_root_pose_to_sim(pose,env_ids=idx)
                robot.write_root_velocity_to_sim(d.default_root_state[idx,7:],env_ids=idx)
                robot.write_joint_state_to_sim(d.default_joint_pos[idx],d.default_joint_vel[idx],env_ids=idx)
                robot.reset(idx)
                sensor.reset(idx)
                robot.update(.001)

            def state(self,i):
                d=robot.data
                q=torch.cat((d.root_pos_w[i]-origins[i],d.root_quat_w[i],d.joint_pos[i,ids]))
                v=torch.cat((d.root_lin_vel_w[i],d.root_ang_vel_b[i],d.joint_vel[i,ids]))
                return q.tolist(),v.tolist()

            def advance(self,actions):
                d=robot.data
                q,v,ff=torch.tensor([a["u"] for a in actions]).split(12,dim=1)
                load=torch.zeros(2,4)
                other=torch.zeros(2,dtype=torch.long)
                for _ in range(30):
                    torque=ff+40*(q-d.joint_pos[:,ids])+v-d.joint_vel[:,ids]
                    robot.set_joint_effort_target(torque.clamp(-limit,limit),joint_ids=ids)
                    robot.write_data_to_sim()
                    ctx.step(render=False)
                    robot.update(.001)
                    sensor.update(.001)
                    forces=sensor.data.net_forces_w[:,:,2].clone()
                    load+=forces[:,sensor_ids]/30
                    forces[:,sensor_ids]=0
                    other+=(forces.abs()>5).any(dim=1)
                feet=d.body_pos_w[:,body]+quat_apply(d.body_quat_w[:,body].reshape(-1,4),
                                                    offsets.repeat(2,1)).reshape(2,4,3)
                rows=[]
                for i in range(2):
                    pos,vel=self.state(i)
                    rows.append(dict(xyz=pos[:3],v=vel,normal=load[i].tolist(),other=int(other[i]),
                                     z=(feet[i,:,2]-.022).tolist(),up=float(rotation(pos)[2,2])))
                return rows

        try:
            if args.sac_steps:
                from online36 import online
                online(folder,Plant(),solve,args.sac_steps,args.aug)
            offsets_epoch = [0,0]
            latest = [-1,-1]
            for mode in ([] if args.sac_steps else args.mode):
                offsets_epoch[:] = [x+1 for x in latest]
                def exchange(batch):
                    packets = [dict(r,epoch=r["epoch"]+offsets_epoch[j]) for j,r in enumerate(batch)]
                    fresh = latest[0] != packets[0]["epoch"] and latest[1] != packets[1]["epoch"]
                    response = solve(packets)
                    if fresh and packets[0]["step"]==0 and offsets_epoch[0]>0 and all(r["epoch"]==0 for r in batch):
                        if response["reset"] != [0,1]:
                            raise RuntimeError("scenario reset")
                        response["reset"] = []
                    for j,r in enumerate(response["actions"]):
                        latest[j] = packets[j]["epoch"]
                        if r is not None:
                            r["epoch"] -= offsets_epoch[j]
                    return response
                rollout(Plant(),exchange,folder/(mode+".json"),mode,
                        ((6,5),(5,6)) if mode=="sync" else ((5,),(5,)),args.ticks)
        finally:
            print("null",file=proc.stdin,flush=True)
            proc.stdout.read()
            if proc.wait()!=0:
                raise RuntimeError("Hub shutdown")
    print("A24 DONE",flush=True)
    # Standalone Isaac Lab installs a STOP callback that renders until play resumes.
    # Unsubscribe it before stopping a headless context.
    ctx.clear_all_callbacks()
    ctx.clear_instance()
    ctx.stop()
    print("CONTEXT RELEASED",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--mode",nargs="+",default=["sync"])
    parser.add_argument("--aug",action="store_true")
    parser.add_argument("--sac-steps",type=int,default=0)
    parser.add_argument("--reserve",action="store_true")
    parser.add_argument("--gen",action="store_true")
    parser.add_argument("--ticks",type=int,default=420)
    args=parser.parse_args()
    app=AppLauncher(headless=True,device="cpu",kit_args="--/app/extensions/registryEnabled=false").app
    try:
        run(args)
        import gc
        gc.collect()
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        app.close(wait_for_replicator=False)
        print("KIT CLOSED",flush=True)
