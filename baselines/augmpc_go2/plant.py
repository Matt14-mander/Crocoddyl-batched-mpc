"""Independent MuJoCo plant. The only commands are inverse dynamics plus joint PD."""
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from metrics import report

from model import FEET
from offline_fk import floating_model


class Plant:
    def __init__(self, folder, kp=40., kv=1., mu=.5, measure=False):
        self.measure = measure
        self.kp, self.kv = kp, kv
        raw = floating_model(folder)
        path = folder / f"plant_{os.getpid()}.xml"
        mj.mj_saveLastXML(str(path), raw)
        xml = ET.parse(path)
        world = xml.find("worldbody")
        ET.SubElement(world, "geom", name="ground", type="plane", size="0 0 0.1",
                      contype="2", conaffinity="1", friction=f"{mu} 0.005 0.0001")
        for geom in world.findall(".//body/geom"):
            geom.set("contype", "1")
            geom.set("conaffinity", "2")
            geom.set("friction", f"{mu} 0.005 0.0001")
            geom.set("solref", "0.005 1")
        model = self.model = mj.MjModel.from_xml_string(ET.tostring(xml.getroot(), encoding="unicode"))
        model.opt.timestep = .001
        model.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
        self.data = d = mj.MjData(model)
        joints = ET.parse(folder / "go2.srdf.xacro").findall("group_state/joint")
        d.qpos[:7] = [0., 0., .296797058 + .022, 1., 0., 0., 0.]
        for i, j in enumerate(joints):
            assert model.joint(j.get("name")).qposadr[0] == 7 + i
            d.qpos[7 + i] = float(j.get("value"))
        self.feet = [model.body(f).id for f in FEET]
        self.limit = np.tile([23.7, 23.7, 45.43], 4)
        mj.mj_forward(model, d)

    def advance(self, row):
        m, d = self.model, self.data
        q, v = np.array(row["q"][7:]), np.array(row["v"][6:])
        normal = np.zeros(4)
        other = 0
        if self.measure:
            xy = np.empty((31, 4, 2))
            loaded = np.zeros((30, 4), bool)
            slip = np.zeros((30, 4, 2))
        for sub in range(30):
            tau = row["tau"] + self.kp*(q - d.qpos[7:]) + self.kv*(v - d.qvel[6:])
            d.qfrc_applied[6:] = np.clip(tau, -self.limit, self.limit)
            mj.mj_step(m, d)
            if self.measure:
                xy[sub] = d.xpos[self.feet, :2]
            for i, c in enumerate(d.contact):
                bodies = m.geom_bodyid[c.geom]
                foot = next((k for k, b in enumerate(self.feet) if b in bodies), None)
                if foot is None:
                    other += 1
                else:
                    force = np.zeros(6)
                    mj.mj_contactForce(m, d, i, force)
                    normal[foot] += force[0] / 30
                    if self.measure and force[0] > 5:
                        # Spatial velocity at the material contact point, relative to static ground.
                        body = self.feet[foot]
                        arm = c.pos - d.subtree_com[m.body_rootid[body]]
                        wx, wy, wz, vx, vy, _ = d.cvel[body]
                        loaded[sub, foot] = True
                        slip[sub, foot] = (vx + wy*arm[2] - wz*arm[1],
                                           vy + wz*arm[0] - wx*arm[2])
        mj.mj_forward(m, d)
        extra = {}
        if self.measure:
            xy[-1] = d.xpos[self.feet, :2]
            travel = np.diff(xy, axis=0)
            extra = dict(foot_xy=xy[-1].tolist(),
                         loaded_dx=travel[:, :, 0][loaded].sum() / 4,
                         free_dx=travel[:, :, 0][~loaded].sum() / 4,
                         slip_dx=slip[:, :, 0].sum() * .001 / 4,
                         slip_path=np.linalg.norm(slip, axis=2).sum() * .001 / 4,
                         loaded_s=loaded.sum() * .001 / 4)
        return dict(**extra, xyz=d.qpos[:3].tolist(), normal=normal.tolist(), other=other,
                    z=[float(d.xpos[b, 2] - .022) for b in self.feet])


if __name__ == "__main__":
    import sys
    for f in sys.argv[2:]:
        plant = Plant(Path(sys.argv[1]))
        rows = [plant.advance(r) for r in json.loads(Path(f).read_text())["trace"]]
        print(f, report(rows))
