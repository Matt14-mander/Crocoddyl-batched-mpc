"""Offline kinematics for measured states, never used as the MPC backend."""
import xml.etree.ElementTree as ET

import mujoco as mj


def floating_model(out):
    robot = ET.parse(out / "go2.urdf.xacro").getroot()
    # Keep the fixed foot frames and add a floating base to the offline model.
    ET.SubElement(ET.SubElement(robot, "mujoco"), "compiler", fusestatic="false", inertiafromgeom="false")
    for link in robot.findall("link"):
        for i, shape in enumerate(link.findall("collision")):
            shape.set("name", f"{link.get('name')}_{i}")
        for visual in link.findall("visual"):
            link.remove(visual)
    ET.SubElement(robot, "link", name="world")
    joint = ET.SubElement(robot, "joint", name="floating_base", type="floating")
    ET.SubElement(joint, "parent", link="world")
    ET.SubElement(joint, "child", link="base")
    model = mj.MjModel.from_xml_string(ET.tostring(robot, encoding="unicode"))
    return model
