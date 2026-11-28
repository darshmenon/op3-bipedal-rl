# Technical Summary

This is the short replacement for the long stage logs. Those logs
(`STAGE3_PPO_SMOKE_TEST.md`, `STAGE4_PPO_TRAINING.md`) are not included in
this repository, so the replay numbers below are reported results whose raw
evidence is not in the repo.

## Pipeline Smoke Test

The Isaac Lab PPO pipeline was verified end-to-end before full training:

- ROBOTIS OP3 articulation loaded into an Isaac Lab physics scene.
- A manager-based locomotion environment was constructed successfully.
- `rsl_rl` PPO built actor/critic networks with 72 observation inputs and 20
  action outputs.
- The reward terms, fall termination, command sampling, and observation/action
  wiring all produced valid logged values.

This confirmed that the environment, robot articulation, PPO runner, and task
configuration were connected correctly before longer training runs.

## Final PPO Setup

- PPO implementation: `rsl_rl` `OnPolicyRunner`.
- Policy action: 20 joint-position targets, covering all OP3 actuated joints.
- Control: PD-tracked joint-position commands.
- Observation: 72-dimensional proprioceptive vector:
  base velocity, angular velocity, projected gravity, commanded velocity,
  joint positions, joint velocities, and previous actions.
- Simulators:
  - Isaac Lab / Isaac Sim 5.1.0 for the task-preferred training track.
  - MuJoCo 3.12.0 for the reproducible CPU-friendly track and final video.

## Reward Design

The final reward uses standard locomotion terms:

- forward/lateral velocity tracking,
- yaw-rate tracking,
- upright torso orientation,
- low vertical velocity,
- low roll/pitch angular velocity,
- torque and joint-acceleration penalties,
- action-rate smoothing,
- foot air-time reward,
- undesired body-contact penalty,
- alive reward,
- termination penalty on falls,
- arm/head joint-deviation penalty.

Two important fixes were found during training:

- Velocity-tracking tolerance had to be tightened because the inherited default
  rewarded near-zero movement too much for OP3's small target speeds.
- The undesired-contact penalty was too harsh for a small humanoid and
  discouraged recoverable knee/hip contacts; reducing it improved survival.

## Best Results

| Checkpoint | Result |
|---|---|
| `checkpoints/op3_walk_mujoco_best.pt` | 23/24 rollouts survived 1000 steps; 91.0% forward tracking; 78.2% backward tracking; 24/24 correct forward/backward sign. |
| `checkpoints/op3_walk_isaac_best.pt` | 127/128 envs survived the full 1000-step episode on the narrow forward-command task. |
| `checkpoints/op3_walk_isaac_wide_command.pt` | 104/128 and 102/128 envs survived in two independent wide-command replay runs. |

The main visual evidence is the `demo/*.mp4` clips (`op3_push_recovery_demo.mp4`,
`op3_push_recovery_short_demo.mp4`, `op3_backward_demo.mp4`), recorded from the
MuJoCo checkpoint in keyboard-teleop mode.

## Recovery Evidence

None of the exported checkpoints was trained with pushes: `push_robot` is
disabled in every Isaac stage they came from, and the MuJoCo environment had
no push code when its checkpoint was trained. Walking stages randomize the
velocity command and apply small reset pose/velocity noise (MuJoCo: small
joint-angle noise).

During evaluation, the MuJoCo demo applies small torso pushes (25 N for
0.01 s, about 0.08 m/s of velocity change on the 3.1 kg robot) and the robot
keeps walking. This shows tolerance to a minor disturbance, not trained or
stress-tested push recovery.

## Negative Results And Limitations

- Several checkpoints looked good on training curves but were worse under
  replay, so final checkpoint selection is based on replay validation rather
  than TensorBoard alone.
- A residual-CPG action architecture was implemented and tested, but it
  plateaued below the plain joint-position PPO checkpoints and was not used as
  the final result.
- Non-RL CPG sign/phase variants were also tested. The best promoted fallback
  variant survived 8/8 envs for 300 steps with mean forward displacement
  `+0.191 m`, and separately survived a push-recovery test with 8/8 alive at
  the push, 8/8 alive at the end, and 0/8 falling after the push. This is
  slower and weaker than PPO, but it is a real feedback fallback rather than
  a fixed animation.
- Turning is not reliable: the MuJoCo checkpoint drifts toward positive yaw
  whatever the commanded sign, and the Isaac wide-command checkpoint shows a
  positive yaw bias too.
- The MuJoCo gait is lopsided (left/right time on the ground 17% / 76%).
  Retraining attempts have not produced a replacement (see below).
- Isaac Lab is heavier to reproduce because it requires the Isaac Sim GPU
  stack, while MuJoCo is the simplest reproduction path.

## Gait Symmetry Retraining Attempts

All six used MuJoCo with 16 envs. "Load" and "leg" are the weights
`gait_symmetry_weight` and `leg_mirror_weight`.

| Run | Warm start | Settings | How it ended (last iteration) | Evaluation |
|---|---|---|---|---|
| 1 | current checkpoint | load -2.0; action std 0.15; entropy 0.001; pushes; forward 0.1 to 0.3 m/s | stopped by hand (60179) | none recorded |
| 2 | current checkpoint | load -2.0, leg -4.0; std 0.1; entropy 0.001 | completed (65998) | 65998: 8/8 falls, imbalance 0.734 |
| 3 | current checkpoint | load -0.4, leg -0.6; std 0.05 | completed (63998) | 60950: 0/8 falls, imbalance 0.923; 62250: imbalance 0.924; none recorded for 63998 |
| 4 | run 3 at 62250 | load -2.0, leg -2.0; std 0.05 | stopped by hand (62635) | 62350: 0/8 falls, imbalance 0.933 |
| 5 | run 3 at 62250 | load -0.4, leg -0.6; mirror loss 4.0; std 0.05 | stopped by hand (62526) | none recorded |
| 6 | run 3 at 62250 | load -0.4, leg -0.6; mirror loss 0.4; std 0.05 | stopped on low swap (62700) | see below |

Unless listed, entropy was 0, there were no pushes, forward commands were 0.1
to 0.25 m/s and yaw commands -0.3 to 0.3 rad/s.

Falls come from one replay of 8 envs x 1000 steps (seed 1000, forward 0.1 to
0.25 m/s, yaw -0.3 to 0.3, no pushes). Imbalance comes from a single 500-step
rollout at 0.15 m/s (`scripts/diagnose_foot_asymmetry.py` as it was then), so it is a rough
figure, especially for a policy that falls.

**Correction:** the "imbalance" figures here average `|L-R|/(L+R)` at each
instant. A normal alternating walk also scores high on that, because one foot
is in the air, so they do not measure left/right symmetry and must not be read
as such. Comparing each foot's average load over the rollout, the current
checkpoint (about 6 N left, 24 N right) is less lopsided than run 6 at 62500
(2.8 N left, 24.7 N right), although the instantaneous figure suggested the
opposite.

Run 6 was compared with the current checkpoint in the same replay. Speed error
is the mean absolute difference between achieved and commanded forward speed.

| Checkpoint | Falls | Speed error (m/s) | Imbalance |
|---|---|---|---|
| current | 0/8 | 0.022 | 0.915 |
| run 6, 62500 | 2/8 | 0.036 | 0.776 |
| run 6, 62600 | 4/8 | 0.063 | 0.835 |
| run 6, 62650 | 3/8 | 0.068 | 0.906 |
| run 6, 62700 | 4/8 | 0.070 | 0.923 |

The current checkpoint was kept. The run logs and result files are not included
in this repository.
