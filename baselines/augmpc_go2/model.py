"""Go2 inputs for the IBRIDO simulator and MPC."""
import copy
from pathlib import Path
import xml.etree.ElementTree as ET

import yaml

URDF = Path(__file__).resolve().parents[2] / "src/crocoddyl_batched_mpc/assets/go2/go2.urdf"
FEET = ("FL_foot", "FR_foot", "RL_foot", "RR_foot")
HOME = {"hip": 0.0, "thigh": 0.8, "calf": -1.6}


def generate(out, template):
    out.mkdir(parents=True, exist_ok=True)
    robot = ET.parse(URDF).getroot()
    robot.set("name", "go2")
    semantic = ET.Element("robot", name="go2")
    group = ET.SubElement(semantic, "group", name="all")
    home = ET.SubElement(semantic, "group_state", name="home", group="all")
    pd = {}
    for link in robot.findall("link"):
        # DAE assets are external. Use the existing collision primitives for display.
        for visual in link.findall("visual"):
            link.remove(visual)
        for collision in link.findall("collision"):
            visual = copy.deepcopy(collision)
            visual.tag = "visual"
            link.append(visual)
    for joint in robot.findall("joint"):
        if joint.get("type") == "fixed":
            continue
        name = joint.attrib["name"]
        q = HOME[name.split("_")[1]]
        limit = joint.find("limit")
        if not float(limit.get("lower")) <= q <= float(limit.get("upper")):
            raise ValueError(name)
        ET.SubElement(group, "joint", name=name)
        ET.SubElement(home, "joint", name=name, value=str(q))
        pd[name] = [40, 1.0]
    if len(home) != 12:
        raise ValueError("Expected 12 Go2 joints")
    tasks = template.read_text(encoding="utf8").replace("distal_link: base_link", "distal_link: base")
    for i, foot in enumerate(FEET, 1):
        if robot.find(f"link[@name='{foot}']/collision/geometry/sphere") is None:
            raise ValueError(foot)
        tasks = tasks.replace(f"ball_{i}", foot)
    # Four times Kyon's 50 N minimum exceeds Go2's weight.
    tasks = tasks.replace("fn_min: 50", "fn_min: 5")
    cfg = yaml.safe_load(tasks)
    if cfg["solver"]["type"] != "ilqr" or tuple(cfg["constraints"]) != FEET:
        raise ValueError("Unexpected upstream task layout")
    for foot in FEET:
        fc = cfg["interaction_" + foot]
        if not fc["enable_fc"] or fc["fn_min"] != 5 or fc["vertex_frames"] != [foot]:
            raise ValueError(fc)
    (out / "tasks.yaml").write_text(tasks, encoding="utf8")
    impedance = {"motor_pd": pd, "startup_motor_pd": copy.deepcopy(pd)}
    (out / "impedance.yaml").write_text(yaml.safe_dump(impedance), encoding="utf8")
    for root, ext in ((robot, "urdf"), (semantic, "srdf")):
        ET.indent(root)
        ET.ElementTree(root).write(out / f"go2.{ext}.xacro", encoding="utf-8")
    # KinDyn requires an explicit free joint. Isaac imports a free root implicitly.
    ET.SubElement(robot, "link", name="world")
    floating = ET.SubElement(robot, "joint", name="floating_base", type="floating")
    ET.SubElement(floating, "parent", link="world")
    ET.SubElement(floating, "child", link="base")
    ET.ElementTree(robot).write(out / "go2_mpc.urdf.xacro", encoding="utf-8")
    return sum(float(m.get("value")) for m in robot.findall("link/inertial/mass"))
