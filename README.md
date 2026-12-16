# ROBOTIS OP3 Bipedal Locomotion

<p align="center"><img src="demo/op3_classical_walk.gif" alt="ROBOTIS classical controller: OP3 walking in MuJoCo" width="420"></p>

PPO-based ROBOTIS OP3 walking in simulation, with a quick MuJoCo replay path
and an Isaac Lab training track.

**Contents:** [Demos](#demos) -
[Classical Controller](#classical-walking-controller-robotis-op3_walking_module) -
[At a Glance](#at-a-glance) -
[Quick Setup](#quick-setup) - [Run & Teleop](#run-ppo-replay) -
[Push Recovery](#push-recovery) - [MuJoCo Training](#mujoco-training) -
[Isaac Lab](docs/ISAAC.md) - [Results](#checkpoint-results) -
[How It Works](#how-the-robot-walks) - [Limitations](#known-limitations) -
[Repo Map](#repository-map)

## Demos

| Forward walking | Push recovery | Backward command |
|:-:|:-:|:-:|
| <img src="demo/op3_forward_walk.gif" width="240"> | <img src="demo/op3_push_recovery.gif" width="240"> | <img src="demo/op3_backward.gif" width="240"> |

Full-length videos (recorded in keyboard-teleop mode, see
[Keyboard Teleoperation](#keyboard-teleoperation)):
[push recovery, 112s](https://drive.google.com/file/d/1k79SAJhUePLvJHiLouJYHg3SCrTJ2YzH/view) -
[push recovery, 66s](https://drive.google.com/file/d/1enJFVIh4-Als44BV-0pAoSJOC_-hRHo-/view) -
[backward, 35s](https://drive.google.com/file/d/1qzYIbD4tANC1o_OIVv5g-hXGavYLQWWD/view).
Pushes are triggered live with the `p` key. The three clips above have no
turning segment; the side-by-side below does, see also [Known Limitations](#known-limitations).

### Classical controller vs neural student, forward / backward / turning

<p align="center"><img src="demo/op3_classical_vs_student.gif" alt="OP3 in MuJoCo: classical controller (left) and behaviour-cloned neural student (right), 8 s each of forward 0.15 m/s, backward 0.15 m/s and turning 0.2 rad/s" width="640"></p>

Both controllers start from standing and stay upright through all three
segments (24 s, MuJoCo, simulation only). [Video](demo/op3_classical_vs_student.mp4).
Recorded with `scripts/record_walking_comparison.py --out demo/op3_classical_vs_student.mp4 "Classical controller=teacher" "Neural student=checkpoints/op3_walk_mujoco_student_bc.pt"`.
Only one run per controller, so this shows the gait, not robustness.

## Classical Walking Controller: ROBOTIS `op3_walking_module`

Python port of ROBOTIS' walking controller for the MuJoCo environment (forward,
backward, turning). [Video](demo/op3_classical_walk.mp4).

```bash
python3 scripts/view_walking_teacher.py --vx 0.15 --wz 0.0
python3 scripts/eval_walking_teacher.py --set x_gain=0.8 --set ramp_s=0
```

### Behaviour cloning student

<p align="center"><img src="demo/op3_student_walk.gif" alt="Neural policy cloned from the classical controller, walking in MuJoCo" width="420"></p>

A neural policy trained by behaviour cloning on the controller
(`scripts/distill_walking_teacher.py`, MuJoCo only, forward, backward and
turning). It passed the same 21-run check as the controller; pushes have not been
tested. [Video](demo/op3_student_walk.mp4).

```bash
python3 scripts/view_walking_teacher.py --policy checkpoints/op3_walk_mujoco_student_bc.pt
```

## At a Glance

- Main checkpoint: `checkpoints/op3_walk_mujoco_best.pt`.
- PPO via `rsl_rl` `OnPolicyRunner`; MuJoCo 3.12.0 (quick path, CPU-only).
- Preferred-stack track: Isaac Sim 5.1.0 / Isaac Lab v2.3.2 - see
  [docs/ISAAC.md](docs/ISAAC.md).
- Suggested test order: **MuJoCo first** (fast, no GPU), Isaac Lab second.

## Quick Setup

MuJoCo replay is the easiest reviewer path and does not need a GPU:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cpu
pip install mujoco==3.12.0 tensordict==0.14.0 numpy==1.26.0 gitpython
pip install --no-deps rsl-rl-lib==3.1.2
```

Every command below assumes this venv is active - check the shell prompt
starts with `(.venv)` before running anything. A new terminal does not
inherit the activation from another one; running a script there without
re-running `source .venv/bin/activate` first will silently fall back to
any system-wide `rsl_rl` install and fail with a confusing
`KeyError: 'actor'` deep in `rsl_rl`'s runner construction, not an
obvious "wrong environment" error.

Full Isaac setup is documented in `SETUP.md`.

A `Dockerfile` is also included, covering the same MuJoCo replay path in a
container instead of a local venv (the Isaac Lab track is not
containerized - see Known Limitations):

```bash
  docker build -t op3-mujoco .
  docker run --rm op3-mujoco \
    python3 scripts/replay_validate_mujoco.py \
      --checkpoint checkpoints/op3_walk_mujoco_best.pt --num_envs 8 --steps 1000 \
      --lin_vel_x_range -0.2 0.2 --ang_vel_z_range -0.3 0.3 --obs_normalization
```

The replay itself takes about a minute (measured: ~52s) after the model
summary prints, simulating 1000 steps x 8 envs
before the fall/tracking results print at the end.

See the Dockerfile's own header comment for the demo-recording variant. The
container covers numeric replay only - it has no display, so the
interactive live viewer and keyboard teleop (see "Keyboard Teleoperation"
below) need the local venv path instead.

## Run PPO Replay

Numeric replay:

```bash
python3 scripts/replay_validate_mujoco.py \
  --checkpoint checkpoints/op3_walk_mujoco_best.pt \
  --num_envs 8 --steps 1000 \
  --lin_vel_x_range -0.2 0.2 \
  --ang_vel_z_range -0.3 0.3 \
  --obs_normalization
```

Live MuJoCo viewer:

```bash
python3 scripts/view_mujoco_policy.py \
  --checkpoint checkpoints/op3_walk_mujoco_best.pt
```

Default (`--mode script`) alternates forward walking with push-recovery
forward shoves, ending on forward walking (never stops).

## Keyboard Teleoperation

```bash
python3 scripts/view_mujoco_policy.py \
  --checkpoint checkpoints/op3_walk_mujoco_best.pt \
  --mode keyboard
```

Focus the MuJoCo viewer window, then use:

```text
w = forward
s = stop
x = backward
a = turn
d = opposite-turn request
p = push disturbance
q = quit
```

Known teleop limitation: this MuJoCo checkpoint does not reliably turn right
or track the opposite yaw command. `a` is the reliable turning demo; `d` sends
the opposite yaw command but may not produce a clean turn.

## Push Recovery

Scripted PPO push recovery:

```bash
python3 scripts/view_mujoco_policy.py \
  --checkpoint checkpoints/op3_walk_mujoco_best.pt \
  --mode script
```

This scripted sequence applies forward torso pushes only;
`scripts/record_mujoco_demo.py` also applies a lateral and a backward push.

These are small disturbances (25 N for 0.01 s, about 0.08 m/s of velocity
change on the 3.1 kg robot), and no exported checkpoint was trained with
pushes. Treat them as a minor-perturbation check, not a push-recovery
benchmark.

Keyboard push recovery:

```bash
python3 scripts/view_mujoco_policy.py \
  --checkpoint checkpoints/op3_walk_mujoco_best.pt \
  --mode keyboard
```

Press `w` to walk, then `p` to apply a forward shove. Press `q` to quit.

**Exact push mechanics** (`push_torso()` in `scripts/view_mujoco_policy.py`):
each `p` press applies a fixed **25N force in the +X (forward) direction**
directly to the torso body (`data.xfrc_applied`), held for 5 simulation
substeps (~0.01s at the default timestep), then released back to zero. It's
always a forward push in the direction of travel -- not sideways, not
backward, and not scaled by anything you set (no CLI flag controls the
magnitude in this script, unlike `record_mujoco_demo.py`'s scripted
sequence, which also includes a lateral and a backward push). Each `p` press is
independent -- you can press it repeatedly to stack disturbances while
walking.

Isaac push recovery: see [docs/ISAAC.md](docs/ISAAC.md).

## MuJoCo Training

Train:

```bash
python3 scripts/train_ppo_mujoco.py \
  --num_envs 64 --max_iterations 60000 \
  --experiment_name my_mujoco_run \
  --lin_vel_x_range -0.2 0.2 \
  --ang_vel_z_range -0.3 0.3 \
  --obs_normalization
```

Training also needs TensorBoard for logging (`pip install tensorboard`).

Resume:

```bash
python3 scripts/train_ppo_mujoco.py \
  --num_envs 64 --max_iterations 100000 \
  --experiment_name my_mujoco_run \
  --lin_vel_x_range -0.2 0.2 \
  --ang_vel_z_range -0.3 0.3 \
  --obs_normalization \
  --checkpoint logs/my_mujoco_run/model_60000.pt
```

## Non-RL Fallback

A non-RL fallback controller is included for comparison. It is a
hand-engineered CPG gait with live roll/pitch feedback. PPO is the stronger
final result, but the fallback now also makes small forward progress.

MuJoCo fallback viewer:

```bash
python3 scripts/view_mujoco_fallback_gait.py
```

MuJoCo fallback keyboard push test:

```bash
python3 scripts/view_mujoco_fallback_gait.py --mode keyboard
```

Focus the MuJoCo window, press `p` to push, and press `q` to quit.

MuJoCo fallback numeric push-recovery test:

```bash
python3 scripts/test_fallback_gait_push_recovery.py \
  --num_envs 8 --max_steps 300 \
  --push_at_step 150
```

Latest local fallback checks:

- Forward progress check: 8/8 survived 300 steps with mean forward
  displacement `+0.191 m`.
- Push-recovery check: 8/8 were alive when the push was applied, 8/8 were
  alive at the end, and 0/8 fell after the push.

This is still weaker and slower than the PPO walking policy, but it is a real
non-RL fallback gait with feedback and push recovery.

Isaac fallback check: see [docs/ISAAC.md](docs/ISAAC.md).

## Checkpoint Results

| Checkpoint | Simulator | Result |
|---|---|---|
| `checkpoints/op3_walk_mujoco_best.pt` | MuJoCo | 23/24 rollouts survived 1000 steps; 91.0% forward tracking; 78.2% backward tracking; 24/24 correct forward/backward sign. |
| `checkpoints/op3_walk_isaac_best.pt` | Isaac Lab | 127/128 envs survived the full 1000-step narrow forward-command episode. |
| `checkpoints/op3_walk_isaac_wide_command.pt` | Isaac Lab | Two wide-command replay runs survived at 104/128 and 102/128 envs. |

## How The Robot Walks

The PPO policy is not replaying a fixed animation. It observes the robot state
each control step and outputs joint-position targets for all 20 actuated OP3
joints. A PD controller tracks those targets in simulation.

Observation vector, 72 dimensions:

- base linear velocity,
- base angular velocity,
- projected gravity / torso orientation,
- commanded velocity,
- joint positions,
- joint velocities,
- previous action.

Action vector, 20 dimensions:

- target joint-position residuals for all OP3 actuated joints.

The policy learned to move by optimizing velocity tracking, survival, upright
torso posture, foot air time, smooth actions, and low torque/jerk.

## RL Debugging

Training curves alone were not trusted. Several checkpoints looked good in
TensorBoard but behaved worse in replay, so final checkpoints were promoted
only after rollout replay measured survival, displacement, velocity tracking,
and fall counts.

Important debugging findings:

- Loose velocity tracking let policies stand still and still score well, so
  the tracking tolerance was tightened.
- The inherited undesired-contact penalty was too harsh for OP3 and punished
  recoverable knee/hip touches, so it was reduced.
- A residual-CPG architecture was tested but plateaued below the plain
  joint-position PPO result.
- MuJoCo PPO produced usable walking but with a visible asymmetric gait.
- Non-RL CPG tuning produced a stable fallback with small forward progress
  and push recovery, but PPO remains the main locomotion result.

## Reward Summary

Final reward terms include linear velocity tracking, yaw-rate tracking,
upright torso orientation, low vertical velocity, low roll/pitch angular
velocity, torque and joint-acceleration penalties, action-rate penalty, foot
air-time reward, undesired-contact penalty, alive reward, termination penalty,
and arm/head joint-deviation penalty.

## Robot Models

MuJoCo:

- Official ROBOTIS OP3 MuJoCo model from `mujoco_menagerie`.
- Vendored at `third_party/mujoco_menagerie/robotis_op3/`.

Isaac Lab:

- Provided source model:
  `ROBOTIS-OP3-Common/op3_description/urdf/robotis_op3.urdf.xacro`.
- Conversion scripts: `scripts/expand_urdf.sh`,
  `scripts/convert_urdf_to_usd.py`.

## Training Duration & Hardware

- Isaac Lab: `num_envs=512`, on a single NVIDIA RTX 3500 Ada (laptop GPU),
  trained across many resumed sessions totaling roughly 2 days of
  wall-clock time.
- MuJoCo: `num_envs=64`, CPU-only, trained in parallel with the Isaac Lab
  run on the same machine.
- The GPU hit a recurring hardware fault (Xid 154, "Node Reboot
  Required") roughly every 1-3 hours of sustained training, requiring a
  full machine reboot each time. `scripts/train_ppo_resilient.sh`
  auto-resumes through ordinary process crashes but not this specific
  fault; a reboot was needed to clear it.
- No multi-GPU or cluster training was used.

## External Code / References

- ROBOTIS' `op3_walking_module` and `op3_kinematics_dynamics`
  ([ROBOTIS-OP3](https://github.com/ROBOTIS-GIT/ROBOTIS-OP3), Apache 2.0) -
  ported to Python in `op3_rl/walking_teacher.py`.
- ROBOTIS's official OP3 MuJoCo model (`robotis_mujoco_menagerie`) -
  source of the actuator PD gains (`stiffness`, `damping`,
  `effort_limit_sim`) used on both simulator tracks.
- Isaac Lab's `LocomotionVelocityRoughEnvCfg` (its ANYmal/Cassie-style
  base config) - source of the reward/observation design, reused per
  the task brief's "reuse, don't reinvent" allowance, then retargeted to
  OP3's joints, command range, and reward weights.
- `rsl_rl`'s `OnPolicyRunner` - the PPO implementation used directly on
  both tracks, not reimplemented.

## Known Limitations

- The MuJoCo PPO gait has visible left/right asymmetry: one leg tends to lead
  while the other trails. Over four 0.15 m/s forward rollouts,
  `op3_walk_mujoco_best.pt` had its left foot on the ground 17% of the time
  and its right foot 76%, with mean loads of 6.1 N and 24.6 N. Retraining
  attempts with symmetry rewards have not produced a replacement. Details:
  [TECHNICAL_SUMMARY.md](TECHNICAL_SUMMARY.md#gait-symmetry-retraining-attempts).
- MuJoCo right/opposite turning is weak, and this isn't limited to
  commanded turns: the policy has a systematic positive-yaw bias, so it
  drifts/turns slowly even under a straight-forward (zero yaw-rate)
  command. Measured, not a per-episode fluke -- `replay_validate_mujoco.py`
  found every achieved yaw velocity coming out positive regardless of
  commanded sign, and a 64-env zero-command check on the Isaac Lab wide
  checkpoint found the same one-directional bias (mean +0.0579 rad/s,
  80% of envs net-positive, all 64 nonzero). Root cause unknown (data
  imbalance, reward-shaping artifact, or something else); fixing it
  properly likely needs more training/reward tuning, not just replay.
- No exported checkpoint was trained with pushes or domain randomization.
- The classical walking controller and the policies copied from it do not recover from pushes. With 10-30 N pushes
  on the torso about every 4 s, the controller, the behaviour cloning student, the DAgger students and the PPO
  fine-tunes from the controller all fell in 21 of 21 runs (seeds 7/42/123, simulation). The controller's only balance
  feedback is the gyro rate, with no tilt angle.
- The behaviour cloning student is brittle: it walks in the nominal case but falls under small action noise. PPO
  fine-tuning from the controller collapsed when the actor was unfrozen (not caused by the observation normalizer,
  checked by swapping normalizer statistics), so none of those runs replaced the student.
- The environment's default standing pose does not stand. With zero action the robot tips to about 50 degrees by
  0.48 s and the episode ends at 0.62-0.70 s (3 seeds). The default is kept because saved checkpoints depend on it;
  `stance_start=True` starts from the controller's stance instead.
- The detailed training log and source `logs/` runs behind the checkpoint
  numbers are not included in this repository.
- Isaac Lab is heavier to reproduce because it requires the full GPU Isaac Sim
  / Isaac Lab stack.
- MuJoCo viewer shutdown may print a GLX/GLFW segfault after the viewer closes.
  This is viewer cleanup instability, not a policy-load failure.

## Repository Map

| Path | Contents |
|---|---|
| `op3_rl/` | Environments, robot config, reward helpers |
| `scripts/` | Training, replay, teleop, push tests, fallback |
| `checkpoints/` | Exported replay-validated checkpoints |
| `demo/` | Demo GIFs and videos |
| `docs/` | Isaac Lab guide, experiment notes |
| `ROBOTIS-OP3-Common/` | Provided OP3 source model |
| `third_party/mujoco_menagerie/robotis_op3/` | Vendored MuJoCo OP3 model |
| `FINAL_REPORT.md` | Short final result |
| `TECHNICAL_SUMMARY.md` | Short technical/training summary |
| `SUBMISSION_FILES.md` | Submission checklist |
