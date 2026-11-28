"""The progress reward must pay for going somewhere, never for rocking back and forth."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from op3_rl.mujoco_env import OP3MujocoVecEnv  # noqa: E402


def _progress(command, velocities, weight=3.0):
    """Mean progress term over a list of forward velocities: reward with the weight minus reward without it."""
    total = []
    for w in (weight, 0.0):
        np.random.seed(0)
        env = OP3MujocoVecEnv(num_envs=1, device="cpu", progress_weight=w, lin_vel_x_range=(command, command))
        env.reset()
        d = env.datas[0]
        d.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)  # upright, so world x is body x
        rewards = []
        for v in velocities:
            d.qvel[0] = v
            rewards.append(env._reward_and_done(0, np.zeros(env.num_actions))[0])
            env._air_time[:] = 0.0
        total.append(np.array(rewards))
    return float(np.mean(total[0] - total[1])) / (weight * env.dt)


def test_walking_at_the_command_earns_full_progress():
    for c in (0.15, -0.15):
        assert abs(_progress(c, [c] * 10) - 1.0) < 1e-5


def test_standing_earns_nothing():
    assert abs(_progress(0.15, [0.0] * 10)) < 1e-5


def test_even_rocking_earns_nothing():
    assert _progress(0.15, [0.15, -0.15] * 5) < 1e-5
    assert _progress(0.15, [0.6, -0.6] * 5) < 1e-5


def test_slow_forward_fast_back_rocking_earns_nothing():
    # zero net movement: four steps at the commanded speed, one step snapping back four times as fast
    for c in (0.15, -0.15):
        assert abs(_progress(c, [c] * 4 + [-4 * c])) < 1e-5


def test_no_zero_net_motion_earns_reward():
    rng = np.random.default_rng(0)
    for _ in range(5):
        v = rng.normal(0.0, 0.3, 20)
        assert _progress(0.15, list(v - v.mean())) <= 1e-5


def test_going_faster_than_commanded_earns_no_extra():
    assert abs(_progress(0.15, [0.45] * 10) - 1.0) < 1e-5
