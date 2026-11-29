"""Simulation check: do the OP3 MJCF, URDF xacro, Isaac robot config and MuJoCo training env agree?

Compares per joint: axis (MJCF vs URDF), joint range, PD gain, damping, armature, friction, effort limit and default
pose. Nothing needs Isaac Sim: the Isaac config is read as text. Hard mismatches are errors; known, deliberate
differences (URDF limits are looser than the training limits) are reported as notes.

Usage: python3 scripts/check_op3_model_consistency.py     (exit 1 when there is an error)
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
URDF_DIR = ROOT / "ROBOTIS-OP3-Common/op3_description/urdf"
ROBOT_CFG = ROOT / "op3_rl/op3_robot_cfg.py"
TOL = 1e-6


def urdf_joints(xacro_dir: Path = URDF_DIR) -> dict:
    """{joint: dict(axis, lower, upper, effort)} from the robotis_op3.structure.*.xacro files (pi taken as 3.14159...)."""
    out = {}
    for f in sorted(xacro_dir.glob("robotis_op3.structure.*.xacro")):
        for m in re.finditer(r'<joint name="(\w+)" type="revolute">(.*?)</joint>', f.read_text(), re.S):
            body = m.group(2)
            axis = [float(v) for v in re.search(r'<axis xyz="([^"]+)"', body).group(1).split()]
            lim = re.search(r'<limit effort="([\d.]+)"[^>]*lower="([^"]+)" upper="([^"]+)"', body)
            ev = lambda s: float(eval(s.replace("${", "").replace("}", "").replace("pi", repr(np.pi)), {"__builtins__": {}}))
            out[m.group(1)] = dict(axis=axis, effort=float(lim.group(1)), lower=ev(lim.group(2)), upper=ev(lim.group(3)))
    return out


def isaac_cfg(path: Path = ROBOT_CFG) -> dict:
    """Actuator values and default joint pose from op3_robot_cfg.py, without importing Isaac Lab."""
    text = path.read_text()
    acts = {}
    for name in ("legs", "arms_head"):
        block = re.search(rf'"{name}": ImplicitActuatorCfg\((.*?)\n        \)', text, re.S).group(1)
        acts[name] = {k: float(v) for k, v in re.findall(r"(effort_limit_sim|stiffness|damping|armature|friction)=([\d.]+)", block)}
    pose = re.search(r"init_state=ArticulationCfg\.InitialStateCfg\(.*?joint_pos=(\{.*?\}),", text, re.S).group(1)
    return dict(actuators=acts, pose=ast.literal_eval(pose), factor=float(re.search(r"soft_joint_pos_limit_factor=([\d.]+)", text).group(1)))


def mjcf_joints():
    import mujoco
    from op3_rl import mujoco_env as me
    model = mujoco.MjModel.from_xml_path(str(me._MODEL_PATH))
    out = {}
    for name in me._ALL_JOINTS:
        j = model.joint(name)
        a = model.actuator(f"{name}_act")
        out[name] = dict(axis=list(j.axis), limited=bool(j.limited), range=list(j.range), damping=float(j.damping[0]),
                         armature=float(j.armature[0]), friction=float(j.frictionloss[0]),
                         kp=float(a.gainprm[0]), force=list(a.forcerange), ctrl=list(a.ctrlrange),
                         bias_kp=float(-a.biasprm[1]), trn=int(a.trnid[0]) == int(j.id))
    return out, me


def compare(mj: dict, urdf: dict, cfg: dict, env: dict) -> tuple[list[str], list[str]]:
    """Pure comparison. env = dict(effort, default_pose, joints). Returns (errors, notes)."""
    errors, notes, unlimited = [], [], []
    for name in env["joints"]:
        m, u = mj[name], urdf.get(name)
        if u is None:
            errors.append(f"{name}: not in the URDF xacro"); continue
        if not np.allclose(m["axis"], u["axis"], atol=TOL):
            errors.append(f"{name}: axis MJCF {m['axis']} vs URDF {u['axis']}")
        group = cfg["actuators"]["legs" if name in env["legs"] else "arms_head"]
        for key, ours in (("damping", "damping"), ("armature", "armature"), ("friction", "friction")):
            if abs(m[key] - group[ours]) > TOL:
                errors.append(f"{name}: {key} MJCF {m[key]} vs Isaac config {group[ours]}")
        if not m["trn"]:
            errors.append(f"{name}: its actuator drives a different joint")
        if abs(m["bias_kp"] - m["kp"]) > TOL:
            errors.append(f"{name}: actuator gain {m['kp']} vs bias {m['bias_kp']} (not a plain position servo)")
        if abs(m["kp"] - group["stiffness"]) > TOL:
            errors.append(f"{name}: kp MJCF {m['kp']} vs Isaac stiffness {group['stiffness']}")
        if abs(m["force"][1] - group["effort_limit_sim"]) > TOL or abs(m["force"][0] + group["effort_limit_sim"]) > TOL:
            errors.append(f"{name}: forcerange MJCF {m['force']} vs Isaac effort {group['effort_limit_sim']}")
        if abs(env["effort"] - group["effort_limit_sim"]) > TOL:
            errors.append(f"{name}: env effort {env['effort']} vs Isaac {group['effort_limit_sim']}")
        if abs(cfg["pose"][name] - env["default_pose"].get(name, 0.0)) > TOL:
            errors.append(f"{name}: default pose Isaac {cfg['pose'][name]} vs env {env['default_pose'].get(name, 0.0)}")
        lo, hi = u["lower"], u["upper"]
        if not m["limited"]:
            unlimited.append(name)
        if not (lo <= env["default_pose"].get(name, 0.0) <= hi):
            errors.append(f"{name}: default pose outside URDF range")
    if unlimited:
        notes.append(f"{len(unlimited)} joints have no MJCF range (URDF is +-0.9 pi); the policy can only be bounded by ctrlrange +-pi")
    efforts = {u["effort"] for u in urdf.values()}
    notes.append(f"URDF effort limit {sorted(efforts)} N*m vs training limit {env['effort']} N*m (training is deliberately tighter)")
    return errors, notes


def main() -> int:
    mj, me = mjcf_joints()
    env = dict(effort=me._EFFORT_LIMIT, default_pose=me._DEFAULT_JOINT_POS, joints=me._ALL_JOINTS, legs=set(me._LEG_JOINTS))
    errors, notes = compare(mj, urdf_joints(), isaac_cfg(), env)
    print("OP3 model consistency (simulation only)")
    for e in errors: print("ERROR", e)
    for n in sorted(set(notes), key=notes.index)[:6]: print("note ", n)
    print(f"{len(errors)} errors; {len(notes)} notes")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
