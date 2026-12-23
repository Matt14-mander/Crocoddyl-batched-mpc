"""Go2 no-policy feedback, motion primitives and planar targets. World linear, body angular input."""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from native import NativeGo2, prepare, schedule, FEET
from metrics import report
from nav_metrics import targets, settled, rotation


class Controller:
    def __init__(self, folder, name, seed=4541, codegen=False):
        self.name = name
        self.mode, self.fb, self.task = name.split("_")
        if self.mode not in ("walk", "trot"):
            raise ValueError(self.mode)
        self.alpha = {"ol":0., "clp":0., "v":1., "mix":.25, "low":.05, "av":1., "direct":1., "cal":1.}[self.fb]
        self.goal = None
        if self.task.startswith("g"):
            self.goal = targets(seed)[int(self.task[1:])]
        elif self.task.startswith("edge"):
            angle = np.deg2rad(float(self.task[4:]))
            self.goal = 5*np.array([np.cos(angle), np.sin(angle)])
        self.stop = False
        self.prev = np.zeros(3)
        prepare(folder, 14, codegen=codegen)
        self.robot = NativeGo2(folder, swing=10)

    def reset(self):
        """Reset phases, SolverRTI and its bootstrap backup without rebuilding the OCP."""
        self.stop = False
        self.prev.fill(0.)
        self.last_twist = np.zeros(6)
        r = self.robot
        r.gm.reset()
        for task, size in (("base_lin_velz", 1), ("base_lin_velxy", 2), ("base_omega", 3)):
            r.ti.getTask(task).setRef(np.zeros((size, 1)))
        for var, val in ((r.model.q, r.model.q0), (r.model.v, r.model.v0)):
            var.setBounds(val, val, nodes=0)
        r.ti.load_initial_guess()

    def command(self, i, q):
        if self.task == "ref":
            return np.array([.1, 0., 0.]) if i >= 5 else np.zeros(3)
        if self.goal is not None:
            err = self.goal - q[:2]
            dist = np.linalg.norm(err)
            self.stop = bool(dist < .09 or (self.stop and dist < .15))
            if self.fb == "direct":
                desired = np.r_[np.clip(err * min(.27/max(dist, .001), 1.6), [-.25,-.19], [.26,.19]), 0.]
            else:
                R = rotation(q)
                yaw = np.arctan2(R[1,0], R[0,0])
                angle = np.arctan2(err[1], err[0]) - yaw
                angle = np.arctan2(np.sin(angle), np.cos(angle))
                speed = min(.24, dist*1.6) * np.clip(1-abs(angle)/.75, 0., 1.)
                turn = np.clip(1.45*angle, -.48, .48)
                desired = np.r_[speed*err/max(dist, .001), turn]
        else:
            self.stop = i >= 155
            desired = np.eye(3)["xyr".index(self.task[0])] * (int(self.task[1:]) / 100)
            if self.fb == "cal":
                desired *= [1.34, 1., .87]
        if i < 5 or self.stop:
            desired[:] = 0
        self.prev += np.clip(desired - self.prev, [-.012,-.012,-.025], [.012,.012,.025])
        return self.prev

    def solve(self, i, q, v, policy=None):
        twist = None
        req = []
        if policy is None:
            cmd = self.command(i, q)
        else:
            # Policy twist is heading-aligned, the task reference is world-aligned.
            R = rotation(q)
            yaw = np.arctan2(R[1,0], R[0,0])
            c,s = np.cos(yaw), np.sin(yaw)
            a = np.clip(policy, -1., 1.)
            if len(a)==3:
                self.stop = np.linalg.norm(self.goal-q[:2]) < (.15 if self.stop else .09)
                desired = np.zeros(6) if self.stop else np.array([a[0],a[1],0.,0.,0.,a[2]])
            else:
                desired = a[:6].copy()
                if len(a)==10 and (self.robot.aligned or i%5 == 0):
                    req = [f for f,flag in zip(FEET,a[6:]) if flag <= 0.]
            if self.robot.aligned and len(a)==10:
                from contact37 import world_twist
                predicted = self.robot.ti.solution["q"][[0,1,2,6,3,4,5],1]
                twist = world_twist(a,rotation(predicted),R)
            else:
                desired *= [.24,.10,.025,.08,.08,.48]
                for pair in (desired[:2], desired[3:5]):
                    pair[:] = [c*pair[0]-s*pair[1],s*pair[0]+c*pair[1]]
                prev = getattr(self, "last_twist", np.zeros(6))
                limits = np.array([.012,.012,.005,.015,.015,.025])
                self.last_twist = twist = prev + np.clip(desired-prev,-limits,limits)
            cmd = twist[[0,1,5]]
        if (policy is None or len(policy) in (3,6)) and i >= 5 and (i-5)%12 == 0 and not self.stop:
            req = schedule(self.mode, 5 + ((i-5)//12)*(23 if self.mode == "walk" else 22))
        state = None if self.fb == "ol" else SimpleNamespace(qpos=q, qvel=v)
        r = self.robot
        r.step(req, cmd[:2], state, twist=twist, blend=self.alpha, body_velocity=rotation(q).T @ v[:3],
               anchor=self.fb in ("av", "direct", "cal"), omega=cmd[2] if self.goal is not None or self.task.startswith("r") else None)
        sol = r.ti.solution
        tau = r.ti.eval_efforts_on_node(1).flatten()
        p = sol["q"][:3,:2]
        pv = rotation(sol["q"][[0,1,2,6,3,4,5],1]) @ sol["v"][:3,1]
        telemetry = []
        if r.aligned and twist is not None:
            phases = np.zeros(31,dtype=int)
            for bit,foot in enumerate(FEET):
                ids = r.gm._contact_timelines[foot].getPhaseIdx(r.gm._flight_phases[foot])
                phases[list(ids)] |= 1 << bit
            fz = [sum(sol[w.getName()][2,1] for w in r.model.cmap[f]) for f in FEET]
            telemetry = [*phases,*fz,*twist]
        return dict(telemetry=telemetry, step=i, cmd=cmd.tolist(), stopping=self.stop, pred=p[:,1].tolist(),
                    dx=(p[:,1]-p[:,0]).tolist(), pv=pv.tolist(),
                    position=sol["q"][7:,2].tolist(), velocity=sol["v"][6:,2].tolist(),
                    torque=tau[-12:].tolist(), defect=float(np.linalg.norm(tau[:6])))


def simulate(folder, name, ticks, seed=4541):
    from plant import Plant
    c = Controller(folder, name, seed)
    plant = Plant(folder)
    d = plant.data
    rows = []
    stop = "budget"
    for i in range(ticks):
        ctrl = c.solve(i, d.qpos, d.qvel)
        if ctrl["defect"] > 10:
            stop = "wrench"
            break
        r = plant.advance(dict(q=[0]*7+ctrl.pop("position"), v=[0]*6+ctrl.pop("velocity"),
                               tau=np.asarray(ctrl.pop("torque"))))
        R = rotation(d.qpos)
        rows.append(dict(**r, **ctrl, v=d.qvel[:6].tolist(), yaw=float(np.arctan2(R[1,0],R[0,0]))))
        if r["other"] or not .18 < r["xyz"][2] < .5 or R[2,2] < .75:
            stop = "physical"
            break
        if c.goal is not None and settled(rows, c.goal):
            stop = "settled"
            break
    s = report(rows) if rows else {"ticks":0}
    s.update(seed=seed, stop=stop, goal=None if c.goal is None else c.goal.tolist())
    print("A2", name, len(rows), flush=True)
    (folder / (name+".json")).write_text(json.dumps(dict(summary=s, rows=rows), allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("names", nargs="+")
    p.add_argument("--ticks", type=int, default=240)
    p.add_argument("--seed", type=int, default=4541)
    p.add_argument("--pipe", action="store_true")
    args = p.parse_args()
    for name in args.names:
        if not args.pipe:
            simulate(args.folder, name, args.ticks, args.seed)
            continue
        controller = Controller(args.folder, name, args.seed)
        def send(value):
            print("GO2>" + json.dumps(value, allow_nan=False), flush=True)
        send(dict(name=name, joints=controller.robot.kd.joint_names()[2:],
                  goal=None if controller.goal is None else controller.goal.tolist()))
        for i, line in enumerate(sys.stdin):
            msg = json.loads(line)
            if msg is None:
                break
            assert msg["step"] == i
            send(controller.solve(i, np.asarray(msg["q"]), np.asarray(msg["v"])))
        del controller
