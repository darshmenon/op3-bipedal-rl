"""The mirror map must match the physics: mirrored state + mirrored action -> mirrored next observation."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from op3_rl.mujoco_env import OP3MujocoVecEnv  # noqa: E402
from op3_rl import mujoco_symmetry as ms  # noqa: E402


def _mirror_state(env, d_src, d_dst):
    jp, js = ms._joint_map()
    d_dst.qpos[:] = d_src.qpos
    d_dst.qvel[:] = d_src.qvel
    q = d_src.qpos
    d_dst.qpos[0:3] = (q[0], -q[1], q[2])
    d_dst.qpos[3:7] = (q[3], -q[4], q[5], -q[6])
    v = d_src.qvel
    d_dst.qvel[0:3] = (v[0], -v[1], v[2])
    d_dst.qvel[3:6] = (-v[3], v[4], -v[5])
    for k in range(20):
        d_dst.qpos[env._joint_qpos_adr[k]] = js[k] * q[env._joint_qpos_adr[jp[k]]]
        d_dst.qvel[env._joint_qvel_adr[k]] = js[k] * v[env._joint_qvel_adr[jp[k]]]


def test_mirror_matches_physics():
    np.random.seed(0); torch.manual_seed(0)
    env = OP3MujocoVecEnv(num_envs=2, device="cpu", lin_vel_x_range=(0.15, 0.15), ang_vel_z_range=(0.2, 0.2), reset_noise_scale=0.1)
    _mirror_state(env, env.datas[0], env.datas[1])
    env.commands[1] = ms.mirror_obs(torch.cat([torch.zeros(9), env.commands[0], torch.zeros(60)]))[9:12]
    env.last_actions[0] = torch.randn(20) * 0.3
    env.last_actions[1] = ms.mirror_actions(env.last_actions[0])
    assert torch.allclose(ms.mirror_obs(env._obs_for(0).clone().detach().float() if False else torch.from_numpy(env._obs_for(0))), torch.from_numpy(env._obs_for(1)), atol=1e-4)
    for _ in range(5):
        a = torch.randn(1, 20) * 0.3
        env.step(torch.cat([a, ms.mirror_actions(a)], dim=0))
    o0 = torch.from_numpy(env._obs_for(0)); o1 = torch.from_numpy(env._obs_for(1))
    err = (ms.mirror_obs(o0) - o1).abs().max().item()
    assert err < 0.05, err


def test_mirror_matches_physics_with_gait_clock():
    np.random.seed(0); torch.manual_seed(0)
    env = OP3MujocoVecEnv(num_envs=2, device="cpu", lin_vel_x_range=(0.15, 0.15), ang_vel_z_range=(0.2, 0.2),
                          reset_noise_scale=0.1, gait_clock=True)
    _mirror_state(env, env.datas[0], env.datas[1])
    env.commands[1] = env.commands[0] * torch.tensor([1.0, -1.0, -1.0])
    env.last_actions[0] = torch.randn(20) * 0.3
    env.last_actions[1] = ms.mirror_actions(env.last_actions[0])
    env._phase[0] = 0.2
    env._phase[1] = 0.7     # mirrored gait: half a period ahead
    o0 = torch.from_numpy(env._obs_for(0)); o1 = torch.from_numpy(env._obs_for(1))
    assert o0.shape == (74,)
    assert torch.allclose(ms.mirror_obs(o0), o1, atol=1e-4)
    for _ in range(5):
        a = torch.randn(1, 20) * 0.3
        env.step(torch.cat([a, ms.mirror_actions(a)], dim=0))
    o0 = torch.from_numpy(env._obs_for(0)); o1 = torch.from_numpy(env._obs_for(1))
    err = (ms.mirror_obs(o0) - o1).abs().max().item()
    assert err < 0.05, err
