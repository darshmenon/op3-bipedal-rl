"""Simulation check of the OP3 MJCF / URDF / Isaac config / training env (scripts/check_op3_model_consistency.py)."""
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import check_op3_model_consistency as c  # noqa: E402


def _data():
    mj, me = c.mjcf_joints()
    env = dict(effort=me._EFFORT_LIMIT, default_pose=me._DEFAULT_JOINT_POS, joints=me._ALL_JOINTS, legs=set(me._LEG_JOINTS))
    return mj, c.urdf_joints(), c.isaac_cfg(), env


def test_repo_models_agree():
    errors, notes = c.compare(*_data())
    assert errors == []
    assert any("effort limit" in n for n in notes)


def test_all_twenty_joints_are_read_from_every_source():
    mj, urdf, cfg, env = _data()
    assert len(env["joints"]) == 20 and set(env["joints"]) <= set(mj) and set(env["joints"]) <= set(urdf)
    assert set(cfg["pose"]) == set(env["joints"])


def test_flipped_axis_is_caught():
    mj, urdf, cfg, env = _data(); urdf = copy.deepcopy(urdf)
    urdf["l_knee"]["axis"] = [0.0, -1.0, 0.0]
    assert any("l_knee: axis" in e for e in c.compare(mj, urdf, cfg, env)[0])


def test_gain_effort_and_pose_changes_are_caught():
    mj, urdf, cfg, env = _data()
    bad = copy.deepcopy(mj); bad["r_hip_pitch"]["kp"] = 30.0
    assert any("r_hip_pitch: kp" in e for e in c.compare(bad, urdf, cfg, env)[0])
    assert any("effort" in e for e in c.compare(mj, urdf, cfg, dict(env, effort=6.0))[0])
    pose = dict(env["default_pose"], l_knee=0.5)
    assert any("l_knee: default pose" in e for e in c.compare(mj, urdf, cfg, dict(env, default_pose=pose))[0])


def test_pose_outside_urdf_range_is_caught():
    mj, urdf, cfg, env = _data(); cfg = copy.deepcopy(cfg); cfg["pose"]["l_knee"] = 4.0
    pose = dict(env["default_pose"], l_knee=4.0)
    errors = c.compare(mj, urdf, cfg, dict(env, default_pose=pose))[0]
    assert any("outside URDF range" in e for e in errors)
