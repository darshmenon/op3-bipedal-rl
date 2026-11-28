"""Check one checkpoint's gait: does it walk, and do both legs share the work?

Reports, per foot, the average load and the fraction of time on the ground, plus the achieved forward speed,
net travel and heading change.
Symmetry is judged only for a robot that walks and stays up: a standing robot loads both feet evenly without walking.
(An instant-by-instant |L-R|/(L+R) is not used: a healthy alternating gait scores high on it.)

Usage:
    python3 scripts/diagnose_foot_asymmetry.py --checkpoint checkpoints/op3_walk_mujoco_best.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from op3_rl.mujoco_env import OP3MujocoVecEnv  # noqa: E402

CONTACT_N = 1.0          # a foot carrying more than this (N) counts as on the ground
MIN_SPEED_FRACTION = 0.5  # walking = at least this fraction of the commanded forward speed
MAX_IMBALANCE = 0.15      # largest left/right gap (load imbalance, ground-time difference) still called symmetric


def summarize_gait(left_n, right_n, forward_mps, command_mps, fell, xy=None, yaw=None, dt=0.02):
    """Per-step foot loads (N) and forward speeds (m/s) -> per-foot figures and a verdict.

    With world-frame positions (N, 2), net travel must also reach MIN_SPEED_FRACTION of the commanded distance:
    forward speed is measured in the body frame, so a robot circling on the spot has it too.
    """
    loads = np.array([left_n, right_n], dtype=np.float64)
    if loads.shape[1] == 0:
        raise ValueError("no steps to summarize")
    load = loads.mean(axis=1)
    ground = (loads > CONTACT_N).mean(axis=1)
    speed = float(np.mean(forward_mps))
    imbalance = float(abs(load[0] - load[1]) / max(load.sum(), 1e-6))
    walking = command_mps != 0 and speed / command_mps >= MIN_SPEED_FRACTION
    travel = {}
    circling = False
    if xy is not None and len(xy) > 1:
        xy = np.asarray(xy, dtype=np.float64)
        travel["net_distance_m"] = float(np.linalg.norm(xy[-1] - xy[0]))
        circling = travel["net_distance_m"] < MIN_SPEED_FRACTION * abs(command_mps) * dt * (len(xy) - 1)
    if yaw is not None and len(yaw) > 1:
        turned = np.unwrap(np.asarray(yaw, dtype=np.float64))
        travel["heading_change_deg"] = float(np.degrees(turned[-1] - turned[0]))
    if fell:
        verdict = "fell: symmetry not judged"
    elif not walking:
        verdict = "not walking: symmetry not judged"
    elif circling:
        verdict = "not getting anywhere: symmetry not judged"
    elif imbalance <= MAX_IMBALANCE and abs(ground[0] - ground[1]) <= MAX_IMBALANCE:
        verdict = "walking, symmetric"
    else:
        verdict = "walking, lopsided"
    return {
        "load_left_n": float(load[0]), "load_right_n": float(load[1]),
        "ground_left": float(ground[0]), "ground_right": float(ground[1]),
        "load_imbalance": imbalance, "speed_mps": speed, "verdict": verdict, **travel,
    }


def main():
    from rsl_rl.runners import OnPolicyRunner  # imported here so summarize_gait works without rsl_rl

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--warmup_steps", type=int, default=50, help="Steps left out of the averages at the start.")
    parser.add_argument("--command", type=float, default=0.15, help="Commanded forward speed (m/s).")
    parser.add_argument("--gait_clock", action="store_true")
    parser.add_argument("--gait_freq_hz", type=float, default=1.25)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--obs_normalization", action="store_true", default=True)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    env = OP3MujocoVecEnv(num_envs=1, device="cpu", lin_vel_x_range=(args.command, args.command),
                          ang_vel_z_range=(0.0, 0.0), gait_clock=args.gait_clock, gait_freq_hz=args.gait_freq_hz)

    train_cfg = {
        "num_steps_per_env": 24,
        "max_iterations": 1,
        "save_interval": 50,
        "experiment_name": "diagnose_asymmetry_scratch",
        "empirical_normalization": None,
        "obs_groups": {"policy": ["policy"]},
        "policy": {
            "class_name": "ActorCritic",
            "init_noise_std": 1.0,
            "actor_obs_normalization": args.obs_normalization,
            "critic_obs_normalization": args.obs_normalization,
            "actor_hidden_dims": [128, 128, 128],
            "critic_hidden_dims": [128, 128, 128],
            "activation": "elu",
        },
        "algorithm": {
            "class_name": "PPO",
            "value_loss_coef": 1.0,
            "use_clipped_value_loss": True,
            "clip_param": 0.2,
            "entropy_coef": 0.0,
            "num_learning_epochs": 5,
            "num_mini_batches": 4,
            "learning_rate": 3e-4,
            "schedule": "adaptive",
            "gamma": 0.99,
            "lam": 0.95,
            "desired_kl": 0.01,
            "max_grad_norm": 1.0,
        },
    }

    runner = OnPolicyRunner(env, train_cfg, log_dir="/tmp/diagnose_asymmetry_scratch", device="cpu")
    runner.load(args.checkpoint)
    policy = runner.get_inference_policy(device="cpu")

    obs, _ = env.reset()
    d = env.datas[0]
    left, right, speed, xy, yaw = [], [], [], [], []
    fell = False
    steps_run = 0

    with torch.inference_mode():
        for _ in range(args.steps):
            obs, _, dones, extras = env.step(policy(obs))
            steps_run += 1
            if bool(dones[0]):  # the env has already reset, so this step's state is not recorded
                fell = not bool(extras["time_outs"][0])
                break
            left.append(env._foot_contact_force(d, env._feet_body_ids[0]))
            right.append(env._foot_contact_force(d, env._feet_body_ids[1]))
            speed.append(env._quat_rotate_inverse(d.qpos[3:7], d.qvel[0:3])[0])
            w, x, y, z = d.qpos[3:7]
            xy.append(d.qpos[0:2].copy())
            yaw.append(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))

    skip = args.warmup_steps if len(left) > args.warmup_steps else 0
    if not left:
        print(f"[diagnose_foot_asymmetry] episode ended on step {steps_run}; nothing to measure")
        return
    r = summarize_gait(left[skip:], right[skip:], speed[skip:], args.command, fell,
                       xy=xy[skip:], yaw=yaw[skip:], dt=env.dt)

    print(f"[diagnose_foot_asymmetry] checkpoint={args.checkpoint} steps_run={steps_run} fell={fell}")
    print(f"  forward speed:   {r['speed_mps']:.3f} m/s (commanded {args.command:.3f})")
    if "net_distance_m" in r:
        print(f"  net travel:      {r['net_distance_m']:.2f} m, heading change {r['heading_change_deg']:+.0f} deg")
    print(f"  average load:    left {r['load_left_n']:.1f} N, right {r['load_right_n']:.1f} N "
          f"(imbalance {r['load_imbalance']:.3f}, 0 = even)")
    print(f"  time on ground:  left {r['ground_left']:.0%}, right {r['ground_right']:.0%}")
    print(f"  verdict:         {r['verdict']}")


if __name__ == "__main__":
    main()
