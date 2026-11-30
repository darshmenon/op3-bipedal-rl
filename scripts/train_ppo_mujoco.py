"""Train OP3 walking with PPO against raw MuJoCo (no Isaac Sim/Isaac Lab
involved), reusing the exact same `rsl_rl` PPO library/hyperparameters
Isaac Lab training uses. See `op3_rl/mujoco_env.py` for why this exists:
fourteen Isaac Lab experiments converged to the same collapse tonight,
and training the same task spec against a different physics engine is a
direct test of whether that's task-spec-general or Isaac-Lab-specific.

Usage:
    python3 scripts/train_ppo_mujoco.py --num_envs 64 --max_iterations 5000
"""

import argparse
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from op3_rl.mujoco_env import OP3MujocoVecEnv  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--max_iterations", type=int, default=5000)
parser.add_argument("--checkpoint", type=str, default=None)
parser.add_argument("--experiment_name", type=str, default="op3_mujoco_walk_easy_rebalanced")
parser.add_argument("--learning_rate", type=float, default=3e-4)
parser.add_argument("--dof_torques_weight", type=float, default=-1.0e-4)
parser.add_argument("--feet_air_time_weight", type=float, default=0.125)
parser.add_argument("--foot_load_asymmetry_weight", type=float, default=0.0)
parser.add_argument("--gait_symmetry_weight", type=float, default=0.0,
                    help="NEGATIVE value penalises time-averaged left/right foot-load imbalance. 0 = off.")
parser.add_argument("--reset_action_std", type=float, default=None,
                    help="After loading --checkpoint, set the policy action noise std to this (a warm start usually "
                    "has std ~0.04, too small to explore a different gait).")
parser.add_argument("--leg_mirror_weight", type=float, default=0.0,
                    help="NEGATIVE value penalises one leg staying forward while the other stays back. 0 = off.")
parser.add_argument("--mirror_loss_coeff", type=float, default=0.0,
                    help="rsl_rl mirror loss: pushes the policy to act as a left/right mirror image of itself "
                    "(op3_rl/mujoco_symmetry.py). 0 = off.")
parser.add_argument("--gait_clock", action="store_true",
                    help="Add sin/cos gait phase to the observation (72 -> 74). A 72-dim --checkpoint is padded: the "
                    "new input weights start at zero, so the policy begins exactly as the old one.")
parser.add_argument("--gait_freq_hz", type=float, default=1.25)
parser.add_argument("--gait_clock_weight", type=float, default=0.0,
                    help="POSITIVE reward for each foot being on the ground when the clock says it should be.")
parser.add_argument("--gait_swing_load_weight", type=float, default=0.0,
                    help="NEGATIVE value penalises load on the foot the gait clock says should be swinging.")
parser.add_argument("--progress_weight", type=float, default=0.0,
                    help="Reward for forward velocity as a fraction of the command (capped at 1). 0 = off.")
parser.add_argument("--overshoot_weight", type=float, default=0.0,
                    help="NEGATIVE value penalises forward speed beyond the command, as a fraction of it. 0 = off.")
parser.add_argument("--yaw_drift_weight", type=float, default=0.0,
                    help="NEGATIVE value penalises the time-averaged yaw rate error (rad/s). 0 = off.")
parser.add_argument("--yaw_drift_tau_s", type=float, default=1.0)
parser.add_argument("--leg_mirror_tau_s", type=float, default=1.5)
parser.add_argument("--gait_symmetry_tau_s", type=float, default=1.0)
parser.add_argument(
    "--entropy_coef", type=float, default=0.0,
    help="PPO entropy bonus. Default 0.0 matches this project's own fix for Cassie's harmful "
    "entropy_coef=0.01 runaway-exploration problem (see STAGE4_PPO_TRAINING.md). Exposed as a CLI "
    "flag to test a separate, later hypothesis: that zero entropy lets PPO permanently lock onto "
    "one mode on symmetric axes (yaw-turn direction, left/right foot loading) early in training with "
    "no pressure ever pulling it back, since std can only shrink. A small nonzero value re-admits "
    "just enough exploration pressure to test that without reintroducing the original runaway-std "
    "problem a full 0.01 caused.",
)
parser.add_argument(
    "--lin_vel_x_range", type=float, nargs=2, default=(0.02, 0.08),
    metavar=("MIN", "MAX"),
    help="Commanded forward velocity range (m/s). Default matches Isaac's tiny-forward stage, but "
    "replay-validating op3_mujoco_walk_easy_rebalanced's converged checkpoint found this range lets "
    "the policy reward-hack by standing still (net x-displacement 0.0m over a full episode) -- see "
    "op3_rl/mujoco_env.py's own comment and STAGE4_PPO_TRAINING.md. Raise this well above the "
    "tracking tolerance to force genuine stepping.",
)
parser.add_argument(
    "--ang_vel_z_range", type=float, nargs=2, default=(0.0, 0.0),
    metavar=("MIN", "MAX"),
    help="Commanded yaw rate range (rad/s). Default 0 (no turning task at all). Set nonzero to add "
    "heading tracking, matching Isaac's walk_easy_rebalanced stage.",
)
parser.add_argument(
    "--freeze_obs_normalizer", action="store_true",
    help="With --obs_normalization: keep the loaded observation mean/std fixed during training instead of letting "
    "PPO update them every step. Default off. The first fine-tune from the classical walking controller "
    "(op3_ppo_teacher_20261130) collapsed after the actor was unfrozen while these statistics moved; "
    "this isolates that suspect.",
)
parser.add_argument(
    "--obs_normalization", action="store_true",
    help="Enable rsl_rl's empirical (running mean/std) observation normalization. Default off, "
    "matching op3_rl/ppo_cfg.py's Isaac Lab config exactly -- but replay-validating "
    "op3_mujoco_walk_hard_curriculum found the policy's behavior doesn't discriminate on the "
    "command at all (walks forward or stands regardless of commanded sign/magnitude), which is "
    "consistent with the command's small raw values (0.02-0.2ish) being swamped by other much "
    "larger-scale observation entries (joint velocities, etc.) with no normalization to rescale "
    "them onto comparable footing. See STAGE4_PPO_TRAINING.md.",
)
parser.add_argument(
    "--command_resample_s", type=float, default=None,
    help="Redraw the velocity command every this many seconds of episode time. Default None keeps the old "
    "rule: one command per episode, held for all 20 s.",
)
parser.add_argument(
    "--lin_vel_y_range", type=float, nargs=2, default=(0.0, 0.0), metavar=("MIN", "MAX"),
    help="Commanded lateral velocity range (m/s). Default 0 (no lateral command), as before.",
)
parser.add_argument(
    "--push_interval_s", type=float, default=None,
    help="Mean seconds between random horizontal torso pushes during training. Default None = no pushes, as before.",
)
parser.add_argument("--push_force_range", type=float, nargs=2, default=(10.0, 30.0), metavar=("MIN", "MAX"),
                    help="Push force magnitude range (N).")
parser.add_argument("--push_duration_s", type=float, default=0.1, help="How long each push is held (s).")
parser.add_argument("--push_ramp_steps", type=int, default=None,
                    help="Ramp push force from --push_ramp_start x to 1.0 x over this many env.step() calls "
                    "(24 per PPO iteration). Default None = full strength from the start.")
parser.add_argument("--push_ramp_start", type=float, default=0.2)
parser.add_argument(
    "--additional_iterations", type=int, default=None,
    help="With --checkpoint: train this many more iterations from the loaded one, instead of counting up to "
    "--max_iterations (a loaded checkpoint carries its own iteration number, e.g. 59999).",
)
parser.add_argument("--stance_start", action="store_true",
                    help="Start every episode in the classical controller's stance (needs --gait_clock, 1.6666667 Hz).")
parser.add_argument("--teacher_weight", type=float, default=0.0,
                    help="NEGATIVE value penalises distance from the classical controller's action. 0 = off.")
parser.add_argument("--critic_warmup_iterations", type=int, default=0,
                    help="With --checkpoint: train only the critic (and observation statistics) for this many "
                    "iterations first, so an untrained value function cannot pull the loaded policy around.")
args = parser.parse_args()
if args.freeze_obs_normalizer and not (args.obs_normalization and args.checkpoint):
    parser.error("--freeze_obs_normalizer needs --obs_normalization and --checkpoint (nothing to freeze otherwise)")
if args.checkpoint and not os.path.isfile(args.checkpoint):
    parser.error(f"checkpoint not found: {args.checkpoint}")

env = OP3MujocoVecEnv(
    num_envs=args.num_envs,
    device="cpu",
    dof_torques_weight=args.dof_torques_weight,
    feet_air_time_weight=args.feet_air_time_weight,
    foot_load_asymmetry_weight=args.foot_load_asymmetry_weight,
    gait_symmetry_weight=args.gait_symmetry_weight,
    gait_symmetry_tau_s=args.gait_symmetry_tau_s,
    leg_mirror_weight=args.leg_mirror_weight,
    leg_mirror_tau_s=args.leg_mirror_tau_s,
    gait_clock=args.gait_clock,
    gait_freq_hz=args.gait_freq_hz,
    gait_clock_weight=args.gait_clock_weight,
    stance_start=args.stance_start,
    teacher_weight=args.teacher_weight,
    gait_swing_load_weight=args.gait_swing_load_weight,
    progress_weight=args.progress_weight,
    overshoot_weight=args.overshoot_weight,
    yaw_drift_weight=args.yaw_drift_weight,
    yaw_drift_tau_s=args.yaw_drift_tau_s,
    lin_vel_x_range=tuple(args.lin_vel_x_range),
    ang_vel_z_range=tuple(args.ang_vel_z_range),
    command_resample_s=args.command_resample_s,
    lin_vel_y_range=tuple(args.lin_vel_y_range),
    push_interval_s=args.push_interval_s,
    push_force_range=tuple(args.push_force_range),
    push_duration_s=args.push_duration_s,
    push_ramp_steps=args.push_ramp_steps,
    push_ramp_start=args.push_ramp_start,
)

# Plain-dict rsl_rl config -- deliberately NOT importing op3_rl/ppo_cfg.py's
# OP3FlatPPORunnerCfg, since that pulls in isaaclab.utils.configclass ->
# isaaclab.utils.mesh -> `pxr` (USD), which only exists inside an active
# Isaac Sim process. This script must run standalone against plain MuJoCo,
# so the config is rebuilt here as a raw dict matching rsl_rl's own native
# schema (see rsl_rl/runners/on_policy_runner.py's `_construct_algorithm`
# for the exact keys/`class_name` string convention). Values match
# op3_rl/ppo_cfg.py's `OP3FlatPPORunnerCfg` exactly -- same hyperparameters,
# just not expressed through Isaac Lab's wrapper classes.
max_iterations = args.max_iterations
experiment_name = args.experiment_name
train_cfg = {
    "num_steps_per_env": 24,
    "max_iterations": max_iterations,
    "save_interval": 50,
    "experiment_name": experiment_name,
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
        "entropy_coef": args.entropy_coef,  # default 0.0 matches Isaac Lab's ppo_cfg.py fix; see --entropy_coef help
        "num_learning_epochs": 5,
        "num_mini_batches": 4,
        "learning_rate": args.learning_rate,
        "schedule": "adaptive",
        "gamma": 0.99,
        "lam": 0.95,
        "desired_kl": 0.01,
        "max_grad_norm": 1.0,
        **(
            {"symmetry_cfg": {
                "use_data_augmentation": False,
                "use_mirror_loss": True,
                "mirror_loss_coeff": args.mirror_loss_coeff,
                "data_augmentation_func": "op3_rl.mujoco_symmetry:data_augmentation_func",
            }}
            if args.mirror_loss_coeff > 0 else {}
        ),
    },
}

print(
    f"[train_ppo_mujoco] num_envs={env.num_envs} num_obs={env.num_obs} num_actions={env.num_actions} "
    f"dt={env.dt} max_episode_length={env.max_episode_length} max_iterations={max_iterations} "
    f"experiment={experiment_name} dof_torques_weight={args.dof_torques_weight} "
    f"lin_vel_x_range={tuple(args.lin_vel_x_range)} ang_vel_z_range={tuple(args.ang_vel_z_range)} "
    f"obs_normalization={args.obs_normalization} entropy_coef={args.entropy_coef} "
    f"command_resample_s={args.command_resample_s} lin_vel_y_range={tuple(args.lin_vel_y_range)} "
    f"push_interval_s={args.push_interval_s} push_force_range={tuple(args.push_force_range)} "
    f"push_duration_s={args.push_duration_s} push_ramp_steps={args.push_ramp_steps}"
)

log_dir = str(Path(__file__).resolve().parent.parent / "logs" / experiment_name)
runner = OnPolicyRunner(env, train_cfg, log_dir=log_dir, device="cpu")

start_iteration = 0
if args.checkpoint:
    load_path, load_opt = args.checkpoint, True
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    old_obs = ckpt["model_state_dict"]["actor.0.weight"].shape[1]
    if "optimizer_state_dict" not in ckpt or "infos" not in ckpt:    # e.g. a distilled policy: weights only
        import tempfile
        ckpt.setdefault("infos", None)
        ckpt.setdefault("iter", 0)
        load_path = tempfile.NamedTemporaryFile(suffix=".pt", delete=False).name
        torch.save(ckpt, load_path)
        load_opt = False
        print("[train_ppo_mujoco] checkpoint has no optimizer state: starting a fresh optimizer")
    if old_obs != env.num_obs:
        assert old_obs == 72 and env.num_obs == 74, f"cannot adapt a {old_obs}-dim checkpoint to {env.num_obs} obs"
        sd = ckpt["model_state_dict"]
        extra = env.num_obs - old_obs
        for k in ("actor.0.weight", "critic.0.weight"):
            sd[k] = torch.cat([sd[k], torch.zeros(sd[k].shape[0], extra)], dim=1)
        for pre in ("actor_obs_normalizer", "critic_obs_normalizer"):
            if f"{pre}._mean" in sd:
                sd[f"{pre}._mean"] = torch.cat([sd[f"{pre}._mean"], torch.zeros(1, extra)], dim=1)
                for s in ("_var", "_std"):
                    sd[f"{pre}.{s}"] = torch.cat([sd[f"{pre}.{s}"], torch.ones(1, extra)], dim=1)
        import tempfile
        load_path = tempfile.NamedTemporaryFile(suffix=".pt", delete=False).name
        torch.save(ckpt, load_path)
        load_opt = False   # optimizer state has the old parameter shapes
        print(f"[train_ppo_mujoco] padded {old_obs}-dim checkpoint to {env.num_obs} obs (new input weights = 0)")
    runner.load(load_path, load_optimizer=load_opt)
    if args.freeze_obs_normalizer:
        from op3_rl.walking_distill import freeze_observation_normalizers
        freeze_observation_normalizers(runner.alg.policy)
        print("[train_ppo_mujoco] observation normalizers frozen")
    start_iteration = runner.current_learning_iteration
    print(f"[train_ppo_mujoco] resumed from {args.checkpoint} at iteration {start_iteration}")
    if args.reset_action_std is not None:
        with torch.no_grad():
            runner.alg.policy.std.fill_(args.reset_action_std)
        print(f"[train_ppo_mujoco] action std reset to {args.reset_action_std}")

if args.additional_iterations is not None:
    max_iterations = start_iteration + args.additional_iterations
remaining_iterations = max(max_iterations - start_iteration, 0)
if remaining_iterations == 0:
    print(f"[train_ppo_mujoco] checkpoint already at/past max_iterations={max_iterations}; nothing to do.")
else:
    warm = min(args.critic_warmup_iterations, remaining_iterations) if args.checkpoint else 0
    if warm:
        actor_params = list(runner.alg.policy.actor.parameters()) + [runner.alg.policy.std]
        for prm in actor_params:
            prm.requires_grad_(False)
        print(f"[train_ppo_mujoco] critic warm-up: policy frozen for {warm} iterations")
        runner.learn(num_learning_iterations=warm, init_at_random_ep_len=True)
        for prm in actor_params:
            prm.requires_grad_(True)
        print("[train_ppo_mujoco] policy unfrozen")
    runner.learn(num_learning_iterations=remaining_iterations - warm, init_at_random_ep_len=warm == 0)

print(f"MuJoCo training run completed. Logs/checkpoints in: {log_dir}")
