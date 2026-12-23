"""Offline checks only. MuJoCo supplies FK and Jacobians, never control actions."""
import argparse
import ast
import json
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from model import FEET, generate
from offline_fk import floating_model
from run import TEMPLATE, commands


def static_check(out, mass):
    model = floating_model(out)
    data = mj.MjData(model)
    assert model.nv == 18 and abs(mj.mj_getTotalmass(model) - mass) < 1e-6
    for j in ET.parse(out / "go2.srdf.xacro").findall("group_state/joint"):
        data.joint(j.get("name")).qpos[:] = float(j.get("value"))
    mj.mj_forward(model, data)
    positions = np.array([data.body(f).xpos.copy() for f in FEET])
    assert np.ptp(positions[:, 2]) < 1e-6
    jac = np.empty((4, 3, model.nv))
    for i, foot in enumerate(FEET):
        mj.mj_jacBody(model, data, jac[i], None, model.body(foot).id)
    normal = jac[:, 2].T
    forces = np.linalg.lstsq(normal[:6], data.qfrc_bias[:6], rcond=None)[0]
    residual = data.qfrc_bias - normal @ forces
    assert np.linalg.norm(residual[:6]) < 1e-6 and np.min(forces) > 5
    robot = ET.parse(out / 'go2.urdf.xacro')
    for j in robot.findall("joint[@type='revolute']"):
        idx = model.joint(j.get("name")).dofadr[0]
        assert abs(residual[idx]) < float(j.find("limit").get("effort"))
    return dict(mass_kg=mass, center_plane_height_m=-positions[0, 2],
                static_normal_N=forces.tolist(), max_joint_Nm=np.max(abs(residual[6:])))


def cli_check(src, out):
    plan = commands(src, out, "go2_test", 2, 6000000, 4541)
    for argv in plan.values():
        tree = ast.parse(Path(argv[1]).read_text(encoding="utf8"))
        flags = {node.args[0].value for node in ast.walk(tree)
                 if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument"
                 and node.args and isinstance(node.args[0], ast.Constant)}
        unknown = {v for v in argv if v.startswith("--")} - flags
        assert not unknown, unknown
    assert "--cloop" in plan["cluster"] and "--sac" in plan["sac"]


if __name__ == "__main__":
    from check_targets import check_targets
    from score import segments

    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, default=Path.home() / "ibrido_ws/src")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder)
        mass = generate(out, args.src / TEMPLATE)
        cli_check(args.src, out)
        metrics = static_check(out, mass)
        home = ET.parse(out / "go2.srdf.xacro").findall("group_state/joint")
        names = [j.get("name") for j in home]
        standing = [0, 0, 0, 0, 0.319, 1, 0, 0, 0] + [float(j.get("value")) for j in home]
        raised = standing.copy()
        raised[9 + names.index("FL_calf_joint")] = -2.1
        rows = [standing, raised] + [standing] * 18 + [[2, 0] + standing[2:]] * 20
        first, second = segments(rows, floating_model(out), names)
        assert first["cycles"]["FL_foot"] == 1 and sum(first["cycles"].values()) == 1
        assert first["stopped"] and not second["stopped"]
        assert not sum(second["cycles"].values())
        print(json.dumps({**metrics, **check_targets(args.src)}, indent=2))
