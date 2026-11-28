"""Opt-in penalties for walking faster than asked and for turning nobody asked for."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from op3_rl.mujoco_env import OP3MujocoVecEnv  # noqa: E402


def _term(name, velocities, yaw_rates, command=0.15, yaw_command=0.0):
    """Per-step value of one penalty term (before its weight): reward with weight -1 minus reward without it."""
    total = []
    for w in (-1.0, 0.0):
        np.random.seed(0)
        env = OP3MujocoVecEnv(num_envs=1, device="cpu", lin_vel_x_range=(command, command),
                              ang_vel_z_range=(yaw_command, yaw_command), **{name: w})
        env.reset()
        d = env.datas[0]
        d.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)  # upright, so world x is body x
        rewards = []
        for v, wz in zip(velocities, yaw_rates):
            d.qvel[0] = v
            d.qvel[5] = wz
            rewards.append(env._reward_and_done(0, np.zeros(env.num_actions))[0])
            env._air_time[:] = 0.0
        total.append(np.array(rewards))
    return (total[1] - total[0]) / env.dt


def test_overshoot_free_at_or_below_the_command():
    for v in (0.0, 0.1, 0.15, -0.3):
        assert np.allclose(_term("overshoot_weight", [v] * 3, [0.0] * 3), 0.0, atol=1e-5)


def test_overshoot_grows_with_excess_speed_in_both_directions():
    assert np.allclose(_term("overshoot_weight", [0.3] * 3, [0.0] * 3), 1.0, atol=1e-5)
    assert np.allclose(_term("overshoot_weight", [-0.45] * 3, [0.0] * 3, command=-0.15), 2.0, atol=1e-5)


def test_steady_unasked_turn_is_penalised():
    p = _term("yaw_drift_weight", [0.15] * 300, [1.1] * 300)
    assert p[0] < 0.05 and abs(p[-1] - 1.1) < 0.01


def test_step_to_step_yaw_sway_is_nearly_free():
    sway = 1.0 * np.sin(2 * np.pi * 1.25 * 0.02 * np.arange(300))
    assert _term("yaw_drift_weight", [0.15] * 300, sway)[100:].max() < 0.2


def test_commanded_turn_is_free_and_ignoring_it_is_not():
    assert np.allclose(_term("yaw_drift_weight", [0.15] * 100, [0.3] * 100, yaw_command=0.3), 0.0, atol=1e-5)
    assert _term("yaw_drift_weight", [0.15] * 300, [0.0] * 300, yaw_command=0.3)[-1] > 0.29


def test_yaw_average_is_cleared_on_reset():
    env = OP3MujocoVecEnv(num_envs=1, device="cpu", yaw_drift_weight=-1.0)
    env.reset()
    env._yaw_err_ema[0] = 1.0
    env._reset_idx(0)
    assert env._yaw_err_ema[0] == 0.0


def test_small_commands_do_not_blow_up_the_speed_terms():
    # 0.2 m/s of sway at a 0.03 m/s command: scaled by 0.1 m/s, not by the command
    assert np.allclose(_term("overshoot_weight", [0.2] * 3, [0.0] * 3, command=0.03), 1.7, atol=1e-5)
    assert np.allclose(_term("progress_weight", [-0.2] * 3, [0.0] * 3, command=0.03), -2.0, atol=1e-5)
