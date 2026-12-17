"""Simulation-only rigid payload attached at the tool origin."""

import xml.etree.ElementTree as ET
from unittest.mock import patch

import numpy as np

from crocoddyl_batched_mpc.models import go2_arm
from crocoddyl_batched_mpc.references.standing_arm import StandingArmReferenceGenerator, reach_task


def payload(mass, offset=(0, 0, 0)):
    if not np.isfinite(mass) or mass < 0:
        raise ValueError("payload mass")
    if np.shape(offset) != (3,) or not np.isfinite(offset).all():
        raise ValueError("payload offset")
    build = go2_arm.build_go2_arm_urdf

    def with_load(config):
        xml = build(config)
        if not mass:
            return xml
        root = ET.fromstring(xml)
        tcp = root.find("./link[@name='z1_tcp']")
        if tcp is None or tcp.find("inertial") is not None:
            raise ValueError("TCP requires a massless frame")
        link = ET.SubElement(tcp, "inertial")
        ET.SubElement(link, "origin", xyz=" ".join(map(str, offset)), rpy="0 0 0")
        ET.SubElement(link, "mass", value=str(mass))
        inertia = str(mass * 0.08**2 / 6)
        ET.SubElement(
            link, "inertia", ixx=inertia, iyy=inertia, izz=inertia, ixy="0", ixz="0", iyz="0"
        )
        return ET.tostring(root, encoding="unicode")

    return patch.object(go2_arm, "build_go2_arm_urdf", with_load)


def check(empty, robot, mass, q, offset=(0, 0, 0)):
    a, b = empty.evaluate(q), robot.evaluate(q)
    j = a.tcp_jacobian
    lever = a.tcp_pose[:3, :3] @ offset
    linear = j[:3] + np.cross(j[3:].T, lever).T
    np.testing.assert_allclose(robot.total_mass - empty.total_mass, mass, atol=1e-10)
    np.testing.assert_allclose(
        b.gravity - a.gravity, -mass * linear.T @ robot.model.gravity.linear, atol=1e-9
    )
    np.testing.assert_allclose(
        b.mass_matrix - a.mass_matrix,
        mass * (linear.T @ linear + 0.08**2 / 6 * j[3:].T @ j[3:]),
        atol=1e-9,
    )
    np.testing.assert_allclose(b.tcp_pose, a.tcp_pose)


def reach(robot, distance):
    q = robot.standing_configuration()
    q[19:] = [0, 1.1, -1.1, 0, 0, 0]
    t = np.arange(161) * 0.05
    pose = robot.evaluate(q).tcp_pose
    p, v, a = reach_task(np.linspace(0, 3, 61), pose, [distance, 0, -0.10])
    poses = np.concatenate((np.repeat(p[:1], 20, 0), p, np.repeat(p[-1:], 20, 0), p[-2::-1]))
    vel = np.concatenate((np.zeros((20, 6)), v, np.zeros((20, 6)), -v[-2::-1]))
    acc = np.concatenate((np.zeros((20, 6)), a, np.zeros((20, 6)), a[-2::-1]))
    return StandingArmReferenceGenerator(
        robot,
        allow_base_rotation=True,
        base_translation_bound=(0.075, 0.06, 0.045),
        base_rotation_bound=0.23,
        max_iterations=160,
    ).generate(q, t, poses, vel, acc)


if __name__ == "__main__":
    base = go2_arm.load_go2_arm()
    print("limits", base.torque_limits)
    for d in (0.1, 0.15, 0.2, 0.25, 0.3, 0.35):
        try:
            w = reach(base, d)
        except ValueError as exc:
            print(d, exc)
            continue
        q0, q1 = w.nominal_states[[0, 80], :25]
        print(d, base.evaluate(q0).tcp_pose[:3, 3], q1[:3] - q0[:3], q1[19:])
        for mass in (0, 1, 2, 3, 4):
            with payload(mass):
                r = go2_arm.load_go2_arm()
                check(base, r, mass, q1)
                print(
                    mass,
                    *[
                        round(max(abs(r.evaluate(q).gravity[-6:]) / r.torque_limits[-6:]), 4)
                        for q in (q0, q1)
                    ],
                )
