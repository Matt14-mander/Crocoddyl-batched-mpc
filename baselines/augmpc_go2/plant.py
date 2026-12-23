"""Independent MuJoCo plant. The only commands are inverse dynamics plus joint PD."""
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from model import FEET
from offline_fk import floating_model


class Plant:
    def __init__(self, folder, kp=40., kv=1.):
        self.kp, self.kv = kp, kv
        raw = floating_model(folder)
        path = folder / f"plant_{os.getpid()}.xml"
        mj.mj_saveLastXML(str(path), raw)
        xml = ET.parse(path)
        world = xml.find("worldbody")
        ET.SubElement(world, "geom", name="ground", type="plane", size="0 0 0.1",
                      contype="2", conaffinity="1", friction="0.5 0.005 0.0001")
        for geom in world.findall(".//body/geom"):
            geom.set("contype", "1")
            geom.set("conaffinity", "2")
            geom.set("friction", "0.5 0.005 0.0001")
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
        for _ in range(30):
            tau = row["tau"] + self.kp*(q - d.qpos[7:]) + self.kv*(v - d.qvel[6:])
            d.qfrc_applied[6:] = np.clip(tau, -self.limit, self.limit)
            mj.mj_step(m, d)
            for i, c in enumerate(d.contact):
                bodies = m.geom_bodyid[c.geom]
                foot = next((k for k, b in enumerate(self.feet) if b in bodies), None)
                if foot is None:
                    other += 1
                else:
                    force = np.zeros(6)
                    mj.mj_contactForce(m, d, i, force)
                    normal[foot] += force[0] / 30
        mj.mj_forward(m, d)
        return dict(xyz=d.qpos[:3].tolist(), normal=normal.tolist(), other=other,
                    z=[float(d.xpos[b, 2] - .022) for b in self.feet])


def report(rows):
    heights = np.array([r["z"] for r in rows])
    loads = np.array([r["normal"] for r in rows])
    lifted = np.zeros(4, bool)
    counts = np.zeros(4, int)
    for z, f in zip(heights, loads):
        lifted |= (z > .03) & (f < 1.)
        landed = lifted & (f > 5.) & (z < .01)
        counts += landed
        lifted[landed] = False
    return dict(ticks=len(rows), final=rows[-1]["xyz"], min_z=min(r["xyz"][2] for r in rows),
                peak=heights.max(0).tolist(), cycles=counts.tolist(),
                nonfoot=sum(r["other"] for r in rows))


if __name__ == "__main__":
    import sys
    for f in sys.argv[2:]:
        plant = Plant(Path(sys.argv[1]))
        rows = [plant.advance(r) for r in json.loads(Path(f).read_text())["trace"]]
        print(f, report(rows))
