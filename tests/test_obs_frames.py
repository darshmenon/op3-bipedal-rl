"""Body-frame angular velocity must not depend on the robot's heading."""
import math
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from op3_rl.mujoco_env import OP3MujocoVecEnv  # noqa: E402


@pytest.mark.parametrize("yaw", [0.0, math.pi / 2, math.pi])
def test_angular_velocity_observation_ignores_heading(yaw):
    env = OP3MujocoVecEnv(num_envs=1, device="cpu")
    env.reset()
    d = env.datas[0]
    d.qpos[3:7] = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
    d.qvel[3:6] = (1.0, 0.0, 0.0)  # roll rate about the body x axis
    mujoco.mj_forward(env.model, d)
    np.testing.assert_allclose(env._obs_for(0)[3:6], (1.0, 0.0, 0.0), atol=1e-6)
