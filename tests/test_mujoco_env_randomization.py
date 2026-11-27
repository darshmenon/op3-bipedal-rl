"""Command resampling and push options of the MuJoCo env. CPU only, 2 envs, no training."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from op3_rl.mujoco_env import OP3MujocoVecEnv  # noqa: E402

ZERO = torch.zeros(2, 20)


def _run(env, steps):
    seen = []
    for _ in range(steps):
        env.step(ZERO)
        seen.append(env.commands.clone().numpy())
    return np.stack(seen)


def test_default_holds_one_command_and_applies_no_push():
    np.random.seed(0)
    env = OP3MujocoVecEnv(2, lin_vel_x_range=(0.02, 0.08))
    env.reset()
    first = env.commands.clone().numpy()
    seen = _run(env, 12)
    assert (seen == first).all()                      # old rule: one command per episode
    assert env.pushes_applied.sum() == 0
    assert not env.datas[0].xfrc_applied.any()


def test_command_is_resampled_inside_an_episode_above_0p2():
    np.random.seed(0)
    env = OP3MujocoVecEnv(2, lin_vel_x_range=(0.3, 0.5), ang_vel_z_range=(-0.3, 0.3),
                          lin_vel_y_range=(-0.1, 0.1), command_resample_s=0.1)   # every 5 env steps
    env.reset()
    seen = _run(env, 12)
    assert env.episode_length_buf.max() < env.max_episode_length      # no reset helped us: this is resampling
    assert len({tuple(c) for c in seen[:, 0]}) >= 3                   # 12 steps = 2 resamples after the reset draw
    assert (seen[:, :, 0] >= 0.3).all() and (seen[:, :, 0] <= 0.5).all()   # max command is above 0.2 m/s
    assert (np.abs(seen[:, :, 1]) <= 0.1).all() and np.abs(seen[:, :, 1]).max() > 0.0
    assert (np.abs(seen[:, :, 2]) <= 0.3).all()


def test_push_is_really_applied_to_the_torso():
    np.random.seed(1)
    env = OP3MujocoVecEnv(2, push_interval_s=0.1, push_force_range=(40.0, 40.0), push_duration_s=0.1)
    env.reset()
    forces, peak = [], 0.0
    for _ in range(14):
        env.step(ZERO)
        forces.append(env.datas[0].xfrc_applied[env._torso_body_id, :3].copy())
        peak = max(peak, float(np.linalg.norm(env.datas[0].qvel[0:2])))
    assert env.pushes_applied.min() >= 1
    seen = np.stack(forces)
    assert np.isclose(np.linalg.norm(seen, axis=1).max(), 40.0)       # the full force reached MuJoCo
    assert np.allclose(seen[:, 2], 0.0)                               # horizontal only

    np.random.seed(1)
    ref = OP3MujocoVecEnv(2)
    ref.reset()
    ref_peak = 0.0
    for _ in range(14):
        ref.step(ZERO)
        ref_peak = max(ref_peak, float(np.linalg.norm(ref.datas[0].qvel[0:2])))
    assert peak > ref_peak + 0.05                                     # and it moved the robot


def test_push_strength_ramps_up_and_default_is_full():
    env = OP3MujocoVecEnv(2, push_interval_s=1.0, push_ramp_steps=100, push_ramp_start=0.2)
    assert np.isclose(env.push_scale(), 0.2)
    env.step_calls = 50
    assert np.isclose(env.push_scale(), 0.6)
    env.step_calls = 1000
    assert np.isclose(env.push_scale(), 1.0)
    assert OP3MujocoVecEnv(2, push_interval_s=1.0).push_scale() == 1.0     # default: no ramp
    # a ramped push is really weaker: first push force is 0.2 x the drawn magnitude
    np.random.seed(2)
    env = OP3MujocoVecEnv(2, push_interval_s=0.1, push_force_range=(50.0, 50.0), push_ramp_steps=10**6)
    env.reset()
    for _ in range(8):
        env.step(ZERO)
    assert env.pushes_applied.min() >= 1
    assert np.isclose(np.linalg.norm(env._push_force[0]), 50.0 * env.push_scale(), rtol=0.01)
