"""Native Horizon bootstrap and one-iteration RTI, with deterministic no-policy requests."""
from pathlib import Path
import argparse
import os
import time
import json
import xml.etree.ElementTree as ET

import casadi as cs
import numpy as np
from casadi_kin_dyn import pycasadi_kin_dyn as ckd
from horizon.problem import Problem
from horizon.rhc.model_description import FullModelInverseDynamics
from horizon.rhc.taskInterface import TaskInterface
from horizon.utils import utils
from phase_manager import pymanager
from aug_mpc.controllers.rhc.horizon_based.gait_manager import GaitManager
from model import FEET


class NativeGo2:
    def __init__(self, folder, stride=None, swing=20):
        self.swing = swing
        self.stride = stride
        kd = self.kd = ckd.CasadiKinDyn((folder / "go2_mpc.urdf.xacro").read_text())
        if (kd.nq(), kd.nv()) != (19, 18):
            raise ValueError("Expected a free Go2 base")
        home = {j.get("name"): float(j.get("value")) for j in
                ET.parse(folder / "go2.srdf.xacro").findall("group_state/joint")}
        base = np.array([0., 0., 0., 0., 0., 0., 1.])
        q = np.r_[base, [home[j] for j in kd.joint_names()[2:]]]
        self.fk = [kd.fk(foot) for foot in FEET]
        base[2] = -float(self.fk[0](q=q)["ee_pos"][2])
        problem = self.problem = Problem(30, receding=True, casadi_type=cs.SX)
        problem.setDt(0.03)
        m = self.model = FullModelInverseDynamics(problem, kd, home, base_init=base)
        ti = self.ti = TaskInterface(problem, m, max_solver_iter=1,
                                    codegen_workdir=str(folder / "codegen"))
        ti.setTaskFromYaml(str(folder / "native.yaml"))
        self.pm = pymanager.PhaseManager(31, debug=False)
        self.aligned = os.environ.get("GO2_A37_PROFILE") == "aug"
        self.gm = GaitManager(ti, self.pm, 10 if self.aligned else 4, flight_duration=swing,
                              post_flight_stance=3 if self.aligned else 6,
                              step_height=.12 if self.aligned else .1, dh=0., phase_force_reg=0.02,
                              custom_opts={"is_open_loop": False})
        for var, initial in ((m.q, m.q0), (m.v, m.v0)):
            var.setBounds(initial, initial, nodes=0)
            var.setInitialGuess(initial)
        for forces in m.cmap.values():
            for f in forces:
                f.setInitialGuess(np.array([0., 0., kd.mass()*9.81/4]))
        lim = kd.velocityLimits()[7:]
        problem.createResidual("vel_lb_barrier", utils.barrier(lim - m.v[7:]))
        problem.createResidual("vel_ub_barrier", utils.barrier1(-lim - m.v[7:]))
        ti.finalize()
        if ti.si.type != "ilqr":
            raise ValueError(ti.si.type)
        t = time.perf_counter()
        ti.bootstrap()
        self.bootstrap_ms = 1000 * (time.perf_counter() - t)
        ti.init_inv_dyn_for_res()
        ti.load_initial_guess()

    def step(self, requests, speed, measured=None, *, body_velocity=None, blend=0., omega=None, anchor=False, twist=None):
        ti, m = self.ti, self.model
        # Rebase the translated warm start only for flat terrain with no absolute footholds.
        if anchor and measured is None:
            raise ValueError("XY anchoring requires measured position")
        if not 0 <= blend <= 1 or (blend and (body_velocity is None or measured is None)):
            raise ValueError("Velocity blending requires a measured body velocity and gain in [0, 1]")
        offset = measured.qpos[:2] - ti.solution["q"][:2, 1] if anchor else None
        for key, var in (("x_opt", self.problem.getState()), ("u_opt", self.problem.getInput())):
            old = ti.solution[key]
            guess = np.column_stack((old[:, 1:], old[:, -1]))
            if anchor and key == "x_opt":
                guess[:2] += offset[:, None]
            var.setInitialGuess(guess)
        q, v = (ti.solution[key][:, 1] for key in ("q", "v"))
        if measured is not None:
            # AugMPC partial feedback. By default root translation and joint velocities stay predicted.
            q, v = q.copy(), v.copy()
            if anchor:
                q[:2] = measured.qpos[:2]
            q[3:7] = measured.qpos[[4, 5, 6, 3]]
            q[7:] = measured.qpos[7:]
            v[3:6] = measured.qvel[3:6]
            if blend:
                v[:3] += blend * (body_velocity - v[:3])
        m.q.setBounds(q, q, nodes=0)
        m.v.setBounds(v, v, nodes=0)
        self.pm.shift()
        for foot in FEET:
            if self.aligned:
                self.gm.set_f_reg(foot, scale=(4-len(requests)) or 4)
            if foot in requests:
                self.gm.add_flight(foot, q)
            else:
                self.gm.add_stand(foot)
            if self.aligned:
                self.gm.update_flight_info(foot)
                self.gm.check_horizon_full(foot)
        self.gm.update()
        xy = [speed, 0.] if np.isscalar(speed) else speed
        ti.getTask("base_lin_velxy").setRef(np.asarray(xy).reshape(2, 1))
        if omega is not None:
            ti.getTask("base_omega").setRef(np.array([[0.], [0.], [omega]]))
        if twist is not None:
            ti.getTask("base_lin_velz").setRef(twist[2:3,None])
            ti.getTask("base_omega").setRef(twist[3:6,None])
        if self.stride is not None:
            for foot in FEET:
                # Apply a common velocity only on the phase manager's active flight nodes.
                ti.getTask("vxy_" + foot).setRef(np.array([[self.stride / (self.swing*.03)], [0.]]))
        ti.rti()
        q1 = ti.solution["q"][:, 1]
        if not np.isfinite(ti.solution["x_opt"]).all():
            raise RuntimeError("Nonfinite state")
        return [*q1, *[float(f(q=q1)["ee_pos"][2]) for f in self.fk]]


def prepare(folder, weight=6., stride=None, codegen=False):
    text = (folder / "tasks.yaml").read_text()
    if codegen:
        if "ilqr.codegen_enabled: true" not in text:
            raise ValueError("Expected Horizon codegen template")
        (folder / "codegen").mkdir(exist_ok=True)
    else:
        text = text.replace("ilqr.codegen_enabled: true", "ilqr.codegen_enabled: false")
    if weight != 6.:
        if text.count("&w_base_vxy 6\n") != 1:
            raise ValueError("Kyon template changed")
        text = text.replace("&w_base_vxy 6\n", f"&w_base_vxy {weight}\n")
    if stride is not None:
        for foot in FEET:
            text = text.replace(f"  - vz_{foot}\n", f"  - vz_{foot}\n  - vxy_{foot}\n")
            text += (f"\nvxy_{foot}:\n  type: Cartesian\n  base_link: world\n"
                     f"  distal_link: {foot}\n  indices: [0, 1]\n"
                     "  cartesian_type: velocity\n  weight: 10.0\n")
    (folder / "native.yaml").write_text(text)


def schedule(mode, i):
    if mode == "single" and i == 5:
        return FEET[:1]
    if mode == "walk" and i >= 5 and (i - 5) % 23 == 0:
        return [(FEET[0], FEET[3], FEET[1], FEET[2])[((i - 5) // 23) % 4]]
    if mode == "trot" and i >= 5 and (i - 5) % 22 == 0:
        return (FEET[0], FEET[3]) if (i - 5) % 44 == 0 else (FEET[1], FEET[2])
    return []


def rollout(folder, mode, ticks, speed):
    robot = NativeGo2(folder)
    trace = []
    for i in range(ticks):
        requests = schedule(mode, i)
        start = time.perf_counter()
        state = robot.step(requests, speed if i >= 5 else 0.)
        ms = 1000 * (time.perf_counter() - start)
        sol = robot.ti.solution
        tau = robot.ti.eval_efforts_on_node(1).flatten()
        trace.append(dict(ms=ms, q=state[:19], clearance=state[19:],
                          v=sol["v"][:, 1].tolist(), tau=tau[-12:].tolist(),
                          f=[sol["f_" + f][:, 1].tolist() for f in FEET],
                          requests=requests, defect=float(np.linalg.norm(tau[:6]))))
        if state[2] < 0.15 or state[2] > 0.6:
            break
    data = dict(mode=mode, speed=speed, ticks=ticks, bootstrap_ms=robot.bootstrap_ms, trace=trace)
    path = folder / f"{mode}_{speed}.json"
    path.write_text(json.dumps(data, allow_nan=False))
    print(mode, len(trace), state[:3], "height", np.max([r["clearance"] for r in trace], 0),
          "defect", max(r["defect"] for r in trace), "timing",
          np.percentile([r["ms"] for r in trace], [50, 95]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--ticks", type=int, default=100)
    p.add_argument("--speed", type=float, default=0.)
    p.add_argument("--mode", choices=["stand", "single", "walk", "trot"], default="stand")
    args = p.parse_args()
    prepare(args.folder)
    rollout(args.folder, args.mode, args.ticks, args.speed)
