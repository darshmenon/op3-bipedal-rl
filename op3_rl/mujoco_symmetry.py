"""Left/right mirror map for the OP3 MuJoCo env's observation (72 dims, 74 with the gait clock) and 20-dim action,
for rsl_rl's mirror loss.

Mirror = reflection across the sagittal plane (y -> -y). Every left/right joint pair has mirrored axes, so a mirrored
joint is the other side's joint with its sign flipped (checked against the default pose and, in
tests/test_mujoco_symmetry.py, against the physics: a mirrored state plus mirrored action gives the mirrored next obs).
Joint order: 12 leg joints (6 left, 6 right), 3 left arm, 3 right arm, head_pan, head_tilt.
"""
from __future__ import annotations

import numpy as np
import torch
from tensordict import TensorDict


def _joint_map() -> tuple[np.ndarray, np.ndarray]:
    perm = np.arange(20)
    sign = -np.ones(20)
    for i in range(6):
        perm[i], perm[i + 6] = i + 6, i
    for i in range(12, 15):
        perm[i], perm[i + 3] = i + 3, i
    sign[19] = 1.0          # head_tilt: pitch about y, unchanged by the reflection
    return perm, sign       # head_pan (18) maps to itself with sign -1 (yaw)


def _obs_map(num_obs: int = 72) -> tuple[np.ndarray, np.ndarray]:
    if num_obs not in (72, 74):
        raise ValueError(f"no mirror map for a {num_obs}-dim observation")
    jp, js = _joint_map()
    perm = np.arange(num_obs)
    sign = np.ones(num_obs)
    sign[72:] = -1.0        # gait clock sin, cos: the mirrored gait is half a period ahead
    sign[0:12] = [1, -1, 1,   -1, 1, -1,   1, -1, 1,   1, -1, -1]  # lin vel, ang vel, gravity, command (vx, vy, wz)
    for block in (12, 32, 52):                                      # joint pos, joint vel, previous action
        perm[block:block + 20] = block + jp
        sign[block:block + 20] = js
    return perm, sign


_OBS_MAPS = {n: _obs_map(n) for n in (72, 74)}
_ACT_PERM, _ACT_SIGN = _joint_map()


def mirror_obs(x: torch.Tensor) -> torch.Tensor:
    if x.shape[-1] not in _OBS_MAPS:
        raise ValueError(f"no mirror map for a {x.shape[-1]}-dim observation")
    perm, sign = _OBS_MAPS[x.shape[-1]]
    return x[..., torch.as_tensor(perm, device=x.device)] * torch.as_tensor(sign, dtype=x.dtype, device=x.device)


def mirror_actions(a: torch.Tensor) -> torch.Tensor:
    return a[..., torch.as_tensor(_ACT_PERM, device=a.device)] * torch.as_tensor(_ACT_SIGN, dtype=a.dtype, device=a.device)


def data_augmentation_func(obs, actions, env=None):
    """rsl_rl convention: returns [original; mirrored] stacked along the batch."""
    if obs is not None:
        x = obs["policy"]
        obs = TensorDict({"policy": torch.cat([x, mirror_obs(x)], dim=0)}, batch_size=[2 * x.shape[0]])
    if actions is not None:
        actions = torch.cat([actions, mirror_actions(actions)], dim=0)
    return obs, actions
