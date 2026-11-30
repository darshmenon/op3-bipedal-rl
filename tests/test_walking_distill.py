"""Behaviour cloning pieces: data collection from the stance, and that training reduces the error."""
import sys
from pathlib import Path

import torch
from tensordict import TensorDict

try:
    import rsl_rl  # noqa: F401
except ImportError:      # CI does not install it
    import pytest

    pytest.skip("needs rsl_rl", allow_module_level=True)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from op3_rl import walking_distill as wd  # noqa: E402
from op3_rl.walking_teacher import WalkParams  # noqa: E402


def test_collect_and_train():
    wd.set_seed(0)
    collector = wd.Collector(WalkParams(x_gain=0.8, ramp_s=0.0), num_envs=2, episode_steps=40)
    x, y, falls = collector.collect(60)
    assert x.shape == (120, wd.NUM_OBS) and y.shape == (120, wd.NUM_ACTIONS) and falls == 0
    assert torch.isfinite(x).all() and torch.isfinite(y).all()
    net = wd.make_network()
    first = wd.train_actor(net, x, y, epochs=1, batch=64)
    last = wd.train_actor(net, x, y, epochs=20, batch=64)
    assert last < 0.5 * first
    _, _, _ = collector.collect(5, net)


def test_frozen_normalizer_keeps_its_statistics():
    net = wd.make_network()
    obs = TensorDict({"policy": torch.randn(32, wd.NUM_OBS) * 3 + 5}, batch_size=[32])
    net.train()
    before = net.actor_obs_normalizer._mean.clone()
    net.update_normalization(obs)
    assert not torch.equal(before, net.actor_obs_normalizer._mean)      # normally it moves
    wd.freeze_observation_normalizers(net)
    frozen = (net.actor_obs_normalizer._mean.clone(), net.critic_obs_normalizer._mean.clone(),
              net.actor_obs_normalizer.count.clone())
    net.update_normalization(obs)
    assert torch.equal(frozen[0], net.actor_obs_normalizer._mean)
    assert torch.equal(frozen[1], net.critic_obs_normalizer._mean)
    assert torch.equal(frozen[2], net.actor_obs_normalizer.count)
