"""The ported walking controller: inverse kinematics checked against the MuJoCo model, gait left/right symmetry."""
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from op3_rl import mujoco_env as me  # noqa: E402
from op3_rl import mujoco_symmetry as ms  # noqa: E402
from op3_rl import walking_teacher as wt  # noqa: E402


def _sole_in_hip_frame(model, data, side):
    """Sole position and yaw relative to the hip yaw joint, in the torso frame."""
    torso = data.body("body_link")
    hip = data.body(f"{side}_hip_yaw_link").xpos
    # the kinematic hip is on the yaw axis, 0.0285 m below the yaw joint
    r = torso.xmat.reshape(3, 3)
    origin = hip + r @ np.array([0.0, 0.0, -0.0285])
    ankle = data.body(f"{side}_ank_roll_link")
    foot_r = ankle.xmat.reshape(3, 3)
    # the ankle roll body sits 0.0241 m behind the ankle pitch axis; x is measured at the pitch axis
    sole = ankle.xpos + foot_r @ np.array([0.0241, 0.0, -wt.ANKLE_M])
    rel = r.T @ (sole - origin)
    fr = r.T @ foot_r
    return rel, np.arctan2(fr[1, 0], fr[0, 0])


def test_inverse_kinematics_matches_the_model():
    model = mujoco.MjModel.from_xml_path(str(me._MODEL_PATH))
    data = mujoco.MjData(model)
    rng = np.random.default_rng(0)
    for side, sign, first in (("l", wt.LEFT_DIR, 0), ("r", wt.RIGHT_DIR, 6)):
        for _ in range(50):
            target = np.array([rng.uniform(-0.05, 0.05), rng.uniform(-0.03, 0.03), -wt.LEG_M + rng.uniform(0.02, 0.07)])
            yaw = rng.uniform(-0.25, 0.25)
            q = wt.leg_ik(*target, 0.0, 0.0, yaw) * sign
            mujoco.mj_resetData(model, data)
            data.qpos[3:7] = (1, 0, 0, 0)
            for k, name in enumerate(me._LEG_JOINTS[first:first + 6]):
                data.qpos[model.joint(name).qposadr[0]] = q[k]
            mujoco.mj_forward(model, data)
            sole, got_yaw = _sole_in_hip_frame(model, data, side)
            assert np.abs(sole - target).max() < 0.002, (side, target, sole - target)
            assert abs(got_yaw - yaw) < 0.03, (side, yaw, got_yaw)


def test_straight_gait_is_mirrored_half_a_period_apart():
    teacher = wt.WalkingTeacher(wt.WalkParams(balance_sign=0.0))
    perm, sign = ms._joint_map()
    for t in np.linspace(0.0, 0.6, 61):
        a = teacher.targets(t, 0.15, 0.0)
        b = teacher.targets(t + 0.3, 0.15, 0.0)
        mirrored = b[perm] * sign
        assert np.abs(a - mirrored).max() < 1e-6, t


def test_left_foot_swings_first_and_each_foot_lifts():
    teacher = wt.WalkingTeacher()
    knee = lambda t: [abs(teacher.leg_angles(t, 0.02, 0.0)[i][3]) for i in (0, 1)]
    assert knee(0.15)[0] > knee(0.15)[1] + 0.2
    assert knee(0.45)[1] > knee(0.45)[0] + 0.2


def test_unreachable_target_is_rejected():
    try:
        wt.leg_ik(0.0, 0.0, -0.4)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_teacher_stance_stays_upright_and_default_pose_does_not():
    import torch
    env = me.OP3MujocoVecEnv(num_envs=1, device="cpu", lin_vel_x_range=(0.0, 0.0), ang_vel_z_range=(0.0, 0.0),
                             gait_clock=True, gait_freq_hz=1.0 / 0.6)
    env.reset()
    policy = wt.TeacherPolicy(env)
    policy.reset_to_stance()
    hold = torch.from_numpy(((policy._stance - env._default_pos) / me._ACTION_SCALE)[None]).float()
    for _ in range(150):
        _, _, done, _ = env.step(hold)
        assert not done[0]
    env.reset()
    fell = any(bool(env.step(torch.zeros(1, 20))[2][0]) for _ in range(150))
    assert fell, "the default pose now stands: reset_to_stance may no longer be needed"


def test_stance_start_and_teacher_penalty():
    import torch
    env = me.OP3MujocoVecEnv(num_envs=2, device="cpu", lin_vel_x_range=(0.15, 0.15), ang_vel_z_range=(0.0, 0.0),
                             gait_clock=True, gait_freq_hz=1.0 / 0.6, stance_start=True, teacher_weight=-1.0)
    env.reset()
    assert (env._phase == 0.5).all()
    teacher_action = torch.from_numpy(env._teacher.actions()).float()
    _, reward_same, done, _ = env.step(teacher_action)
    env.reset()
    _, reward_off, _, _ = env.step(teacher_action + 1.0)
    assert not done.any()
    assert (reward_same > reward_off).all()


def test_gait_report_smoothness_of_a_sine():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import gait_report
    t = np.linspace(0.0, 2.0, 401)
    q = np.stack([0.1 * np.sin(2 * np.pi * t), np.zeros_like(t)], axis=1)
    s = gait_report.smoothness(t, q)
    assert abs(s["max_speed"] - 0.1 * 2 * np.pi) < 0.01
    assert abs(s["max_acc"] - 0.1 * (2 * np.pi) ** 2) < 0.1


def test_teacher_passes_the_written_bar_slow():
    """The 21-run bar on seed 7 (about 1 min). Runs only with OP3_SLOW=1 so CI stays fast."""
    import os
    import pytest
    if os.environ.get("OP3_SLOW") != "1":
        pytest.skip("set OP3_SLOW=1 to run")
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import eval_walking_teacher as ev
    from checkpoint_keep_rule import summarize
    params = wt.WalkParams()
    runs = [ev.rollout(params, x, w, 7) for x, w in ev.COMMANDS]
    assert ev.verdict(summarize(runs)) == []


def test_tilt_gain_is_off_by_default_and_reacts_to_tilt():
    import torch
    env = me.OP3MujocoVecEnv(num_envs=1, device="cpu", lin_vel_x_range=(0.15, 0.15), ang_vel_z_range=(0.0, 0.0),
                             gait_clock=True, gait_freq_hz=1.0 / 0.6)
    env.reset()
    plain = wt.TeacherPolicy(env, wt.WalkParams(ramp_s=0.0))
    plain.reset_to_stance()
    base = plain.actions().copy()
    assert wt.WalkParams().tilt_gain == 0.0
    tilted = wt.TeacherPolicy(env, wt.WalkParams(ramp_s=0.0, tilt_gain=5.0))
    assert np.allclose(tilted.actions(), base)                      # upright: no tilt, same action
    half = np.radians(8.0) / 2                                      # pitch the torso 8 degrees about y
    env.datas[0].qpos[3:7] = (np.cos(half), 0.0, np.sin(half), 0.0)
    assert not np.allclose(tilted.actions(), base)
    assert np.allclose(plain.actions(), base, atol=1e-6)            # without the gain the tilt is ignored
