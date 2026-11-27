# Isaac Lab Guide

Moved out of the main README. Setup is in `../SETUP.md`.

## Isaac Lab Launch

Use this path after completing the setup in `SETUP.md`:

```bash
bash scripts/setup_env.sh
cd IsaacLab
```

**Every `./isaaclab.sh` command below must run from inside `IsaacLab/`** --
it isn't in the repo root, so `./isaaclab.sh` on its own fails with
`bash: ./isaaclab.sh: No such file or directory`. Each block below starts
with its own `cd IsaacLab` so it works standalone (e.g. pasted into a fresh
terminal), even if you already ran the `cd` above -- if you're already
inside `IsaacLab/`, drop that block's leading `cd IsaacLab` line or it'll
just fail with the same "No such file or directory" (harmless, since you're
already where it wanted to put you).

Isaac numeric replay:

```bash
cd IsaacLab
./isaaclab.sh -p ../scripts/diagnose_walk_numeric.py \
  --checkpoint ../checkpoints/op3_walk_isaac_best.pt \
  --stage walk_tiny_forward_low_undesired_contact \
  --num_envs 128 --max_steps 300 \
  --obs_normalization
```

Isaac live viewer:

```bash
cd IsaacLab
./isaaclab.sh -p ../scripts/view_ppo_policy.py \
  --checkpoint ../checkpoints/op3_walk_isaac_best.pt \
  --stage walk_tiny_forward_low_undesired_contact \
  --num_envs 1 --max_steps 300 \
  --obs_normalization
```

This will look nearly stationary -- that's expected, not a bug.
`walk_tiny_forward_low_undesired_contact` sets a tiny
`lin_vel_x = (0.02, 0.08)` forward-command range in the environment config
(`op3_rl/op3_env_cfg.py`). The wide-command stage,
`walk_easy_rebalanced_low_undesired_contact`, samples
`lin_vel_x = (-0.2, 0.2)`, `lin_vel_y = (-0.1, 0.1)` and
`ang_vel_z = (-0.3, 0.3)`. To see forward walking without the keyboard-focus
hassle of the teleop script below, pass `--cmd_vel` to override the
sampled command with a fixed value for the whole run -- no keyboard
interaction needed, works headless too:

```bash
cd IsaacLab
./isaaclab.sh -p ../scripts/view_ppo_policy.py \
  --checkpoint ../checkpoints/op3_walk_isaac_wide_command.pt \
  --stage walk_easy_rebalanced_low_undesired_contact \
  --num_envs 1 --max_steps 600 \
  --cmd_vel 0.15 0 0 \
  --obs_normalization
```

`--cmd_vel LIN_X LIN_Y ANG_Z` also prints `achieved_vel`/`net_disp`
telemetry alongside `cmd` each step, so you can confirm real tracking
numerically instead of eyeballing the viewport -- same fields the teleop
script below prints. Use `op3_walk_isaac_wide_command.pt` here (not
`op3_walk_isaac_best.pt`), same reasoning as the teleop section below.
For interactive control instead of a fixed value, use the teleop script,
which overrides the command from the keyboard live instead of a single
fixed CLI value.

Isaac keyboard teleop:

```bash
cd IsaacLab
./isaaclab.sh -p ../scripts/teleop_play_ppo.py \
  --checkpoint ../checkpoints/op3_walk_isaac_wide_command.pt \
  --stage walk_easy_rebalanced_low_undesired_contact \
  --mode keyboard \
  --headless false
```

**How to make it walk forward:**

1. Wait for the Isaac Sim window to finish loading (`[teleop-play] step=0000 ...` lines start printing in the terminal).
2. Click on the **terminal window** you launched this from -- not the Isaac
   Sim 3D viewport. Keyboard input is read from the terminal's raw stdin
   (`termios`/`tty`), not from clicks inside the graphics window, so typing
   into the viewport (or into an open menu there, e.g. the RTX rendering
   dropdown) does nothing.
3. With the terminal focused, press `w`. That overrides the sampled command
   with a forward command (`--forward_vel`, default 0.06 m/s). Other keys:
   `s` stop, `a`/`d` turn (yaw tracking is unreliable), `q` quit.
4. Check it's actually moving from the printed telemetry, not just the
   viewport: `[teleop-play] step=... cmd=(+0.060,...) achieved_vel=(...)
   net_disp=...m`. `achieved_vel`'s first number should track close to
   `cmd`'s, and `net_disp` (total distance moved) should keep climbing. At
   0.06 m/s the robot covers only ~0.3m over 5 real-time seconds, so it
   will look slow even when it's genuinely tracking -- the numbers are the
   reliable signal, not a glance at the viewport. Add `--max_steps 2000` (or
   higher) if the default 300-step episode ends before you're done watching.

Use `op3_walk_isaac_wide_command.pt` here, not `op3_walk_isaac_best.pt` --
it's the checkpoint actually validated on this stage's lateral/randomized
range, so it tracks an overridden command more reliably. Even so, expect
imperfect tracking under a held command: this checkpoint was trained
against periodically-resampled commands, so holding one value fixed for
hundreds of steps (as this script does) is a harder, out-of-distribution
test.

Isaac push test (neither Isaac walking checkpoint was trained with pushes, and
no result for this test is recorded in this repository):

```bash
cd IsaacLab
./isaaclab.sh -p ../scripts/view_ppo_policy.py \
  --checkpoint ../checkpoints/op3_walk_isaac_best.pt \
  --stage walk_tiny_forward_low_undesired_contact \
  --num_envs 1 --max_steps 300 \
  --push_at_step 100 --push_vel 0.3 --hold_s 10 \
  --obs_normalization
```

Wide-command Isaac checkpoint:

```bash
cd IsaacLab
./isaaclab.sh -p ../scripts/diagnose_walk_numeric.py \
  --checkpoint ../checkpoints/op3_walk_isaac_wide_command.pt \
  --stage walk_easy_rebalanced_low_undesired_contact \
  --num_envs 128 --max_steps 1000 \
  --obs_normalization
```

## Isaac Training

```bash
bash scripts/setup_env.sh
cd IsaacLab
./isaaclab.sh -p ../scripts/train_ppo.py \
  --stage walk_easy_rebalanced_low_undesired_contact \
  --num_envs 512 --max_iterations 55000 \
  --experiment_name my_isaac_run \
  --learning_rate 3e-4 \
  --dof_torques_weight=-1.0e-4 \
  --obs_normalization
```

## Isaac Fallback

```bash
cd IsaacLab
./isaaclab.sh -p ../scripts/fallback_gait_controller.py \
  --num_envs 8 --max_steps 300
```

