"""Behaviour cloning and DAgger from the classical walking controller into the PPO network layout (simulation).

The student is an rsl_rl `ActorCritic` with the same size as the PPO policies, so a distilled checkpoint can be replayed
by the same tools and fine-tuned later (only the actor is trained here; the critic stays untrained).
"""
from __future__ import annotations

import contextlib
import io

import numpy as np
import torch
from rsl_rl.modules import ActorCritic
from tensordict import TensorDict

from op3_rl import mujoco_symmetry as ms
from op3_rl.mujoco_env import OP3MujocoVecEnv
from op3_rl.walking_teacher import TeacherPolicy, WalkParams

NUM_OBS, NUM_ACTIONS = 74, 20


def make_network() -> ActorCritic:
    obs = TensorDict({"policy": torch.zeros(1, NUM_OBS)}, batch_size=[1])
    with contextlib.redirect_stdout(io.StringIO()):
        return ActorCritic(obs, {"policy": ["policy"], "critic": ["policy"]}, NUM_ACTIONS, actor_obs_normalization=True,
                           critic_obs_normalization=True, actor_hidden_dims=[128] * 3, critic_hidden_dims=[128] * 3,
                           activation="elu", init_noise_std=0.1)


class Collector:
    """Runs several envs from the teacher's stance and labels every visited state with the teacher's action."""

    def __init__(self, params: WalkParams, num_envs: int = 16, vx=(-0.2, 0.2), wz=(-0.2, 0.2), episode_steps: int = 400,
                 push_interval_s: float | None = None):
        self.env = OP3MujocoVecEnv(num_envs=num_envs, device="cpu", lin_vel_x_range=vx, ang_vel_z_range=wz,
                                   gait_clock=True, gait_freq_hz=1.0 / params.period, push_interval_s=push_interval_s)
        self.env.max_episode_length = episode_steps
        self.teacher = TeacherPolicy(self.env, params)

    def collect(self, steps: int, student: ActorCritic | None = None):
        """(observations, teacher actions, falls). The teacher drives when `student` is None."""
        env = self.env
        env.reset()
        for i in range(env.num_envs):
            obs = self.teacher.reset_to_stance(i)
        xs, ys, falls = [], [], 0
        for _ in range(steps):
            label = torch.from_numpy(self.teacher.actions()).float()
            xs.append(obs["policy"].clone())
            ys.append(label)
            with torch.inference_mode():
                action = label if student is None else student.act_inference(obs)
            obs, _, done, extras = env.step(action)
            for i in torch.nonzero(done).flatten().tolist():
                falls += not bool(extras["time_outs"][i])
                obs = self.teacher.reset_to_stance(i)
        return torch.cat(xs), torch.cat(ys), falls


def train_actor(net: ActorCritic, x: torch.Tensor, y: torch.Tensor, epochs: int = 30, batch: int = 1024,
                lr: float = 1e-3, mirror: bool = True, seed: int = 0) -> float:
    """Fit the actor mean to the teacher actions (mean squared error); returns the last epoch's loss."""
    if mirror:   # the controller is left/right symmetric, so mirrored pairs are equally valid examples
        x = torch.cat([x, ms.mirror_obs(x)])
        y = torch.cat([y, ms.mirror_actions(y)])
    norm = net.actor_obs_normalizer
    norm._mean.copy_(x.mean(0, keepdim=True))
    # a floor keeps nearly constant inputs (e.g. head joints) from being blown up
    norm._var.copy_(x.var(0, keepdim=True).clamp_min(1e-2))
    norm._std.copy_(norm._var.sqrt())
    norm.count.fill_(len(x))
    opt = torch.optim.Adam(net.actor.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        inputs = norm(x)
    for _ in range(epochs):
        total = 0.0
        for idx in torch.randperm(len(x), generator=gen).split(batch):
            loss = torch.nn.functional.mse_loss(net.actor(inputs[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        sched.step()
    return total / len(x)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def freeze_observation_normalizers(policy) -> None:
    """Stop rsl_rl's PPO from updating the observation normalizers while it collects rollouts.

    PPO calls policy.update_normalization(obs) on every step, which moves the mean and variance the loaded actor was
    fitted with. The saved statistics stay as they are and are still applied to the inputs."""
    policy.update_normalization = lambda obs: None
