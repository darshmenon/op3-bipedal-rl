# OP3 Gait Clock Experiment (draft, not run)

Date: 2026-11-27. Status: proposal for review. Nothing here has been trained.

## Question

Can a gait clock make `op3_walk_mujoco_best.pt` use both legs without more
falls? Six runs with symmetry penalties (two with a mirror loss) did not
produce a replacement.

## Training command

```bash
source .venv/bin/activate
OMP_NUM_THREADS=1 nice -n 19 python scripts/train_ppo_mujoco.py \
  --experiment_name op3_mujoco_gaitclock1 \
  --checkpoint checkpoints/op3_walk_mujoco_best.pt \
  --num_envs 16 --additional_iterations 1500 --obs_normalization \
  --lin_vel_x_range 0.1 0.25 --lin_vel_y_range 0 0 --ang_vel_z_range -0.3 0.3 \
  --command_resample_s 4 --reset_action_std 0.1 --entropy_coef 0.0 \
  --gait_clock --gait_clock_weight 1.0 --gait_freq_hz "$GAIT_HZ"
```

Left at 0: `--gait_symmetry_weight`, `--leg_mirror_weight`,
`--foot_load_asymmetry_weight`, `--mirror_loss_coeff`. No pushes.

## Choices

- **No mirror loss.** One change at a time. The current mirror map is also
  72-dim only, so it does not work with the 74-dim observation.
- **Clock weight 1.0.** The reward is `weight * match`, match in [0, 1]. From
  the stance windows, match is 1.0 for a gait on the clock, about 0.60 with
  both feet always down, and 0.50 with one foot always down and the other
  always up. At weight 1.0 the most that alternating can add over one-legged
  standing is 0.5 per step before `dt`, against 3.0 for forward tracking.
  Penalties of 0.4 and 0.6 (run 3) left imbalance at 0.92.
- **Action std 0.1.** Std 0.05 may explore too little. Run 2 used 0.1 and fell
  in 8/8 replays, but it also had a leg penalty of 4.0, so the cause is unknown.
- **Commands above 0.1 m/s.** At 0.1 or lower the clock, air-time and symmetry
  terms are switched off.

## Review findings to settle before launch

From a read-only review by a second session; the reward code is unchanged.

- **Weak signal.** From a one-leg gait, planting both feet raises match by only
  0.1. From both feet down, the most the clock adds at weight 1.0 is 0.4, equal
  to the forward tracking lost with about 0.019 m/s of extra velocity error. The
  clock may be ignored. Option: score only the swing windows (the swing foot
  must be airborne). Subtracting a constant 0.6 would not change which gait
  scores higher.
- **Tapping exploit.** Any floor contact counts, with no load or clearance
  requirement, so brief toe lifts could earn full match. Log each foot's swing
  duration and clearance, and the tracking term next to match.
- **Padding.** The new inputs start with zero weights, so outputs are unchanged
  at the first step. The optimizer is reset, so watch the first iterations. The
  padded temporary checkpoint is not deleted.
- **Air-time term.** At 1.25 Hz, swing lasts about 0.32 s, so the existing term
  (air time minus 0.5 s) is slightly negative at each touchdown.

## Before launch

1. Set `GAIT_HZ`. Measure each foot's step frequency on the current
   checkpoint; the 1.25 Hz default has not been compared with it. The "foot
   contact-state switches" replay line counts the left foot only.
2. Update the scorer to pass `--gait_clock --gait_freq_hz` for new checkpoints
   (not for the old one), and to report each foot's contact switches.
3. Machine: load below 8, no simulator running, SwapFree above 2 GB, disk free
   above 12 GB.

## Stop conditions

Stop if SwapFree drops below 1 GB, disk free drops below 12 GB, or any NaN
appears. Four of the earlier runs ended early, so keep checkpoints every 50
iterations (the current default).

## Evaluation and keep rule

Replay old and new with 8 envs x 1000 steps for seeds 1000, 1001 and 1002
(24 episodes each), forward 0.1 to 0.25 m/s, yaw -0.3 to 0.3, no pushes. Run
`diagnose_foot_asymmetry.py` for seeds 0, 1 and 2.

Note: the script now reports per-foot average load, time on ground, forward
speed and a verdict. Its "load imbalance" compares the two average loads, so it
is not the instant-by-instant ratio the 0.6 threshold below was written for.

Keep the new checkpoint only if all hold:

- falls are no more than the old checkpoint's,
- mean absolute forward speed error is at most 1.2 x old + 0.005 m/s,
- mean imbalance is below 0.6,
- net displacement and both feet's contact switches show it is walking.

## Later option: mirror loss with the clock (not applied)

Mirroring left and right is a half-period phase shift, so sin and cos both
change sign. In the stance windows, `s -> -s` swaps the left and right
expected contacts. Sketch for `op3_rl/mujoco_symmetry.py`:

```python
def _obs_map(num_obs: int = 72):
    perm = np.arange(num_obs)
    sign = np.ones(num_obs)
    ...  # existing 72 entries unchanged
    if num_obs == 74:
        sign[72:74] = -1.0   # sin, cos of the gait phase
    return perm, sign
```

`mirror_obs` would then pick the map from `x.shape[-1]` (72 or 74). Before use,
extend the physics test: `gait_clock=True`, mirrored env phase set to
`(phase + 0.5) % 1.0`, compare all 74 values.

## Not covered

- `view_mujoco_policy.py` and `record_mujoco_demo.py` were not given a
  `--gait_clock` option in this change, so check them before making demos.
- The new reward term and the 72-to-74 checkpoint padding have no tests.

## Results (28 Nov 2026, MuJoCo, seeds 7, 42, 123)

The 0.6 imbalance threshold above refers to the old instant-by-instant metric.
The runs below were judged with `scripts/keep_rule.py` (world-frame travel,
heading error and leg balance over 20 s), which is stricter.

| run | outcome | reason |
|---|---|---|
| gaitwalk1 (model_8000) | withdrawn | Passed on body-frame speed and imbalance (0.036 vs old 0.603), but a world-frame check showed it walks in a small circle (heading change 1234 to 1366 deg in 20 s, ends 0.3 to 0.4 m from start). Also fell 3/3 walking backward. |
| gaityaw1 (model_15999) | old kept | 3 falls vs 0; heading error 158 to 417 deg; only 2/21 runs upright, travelling and even. |
| yaw2 (model_61000) | old kept | No falls, but heading error above the limit on 6 of 7 commands and 0/21 runs even; imbalance 0.546 against old 0.494. |

The repo checkpoint was not replaced. Scoring: `scripts/score_gc.py`
(`--compare CHECKPOINT` scores one checkpoint against the old one). It still
uses `/home/asimov/retrain_op3` paths and the `.venv` interpreter, so edit those
before running it elsewhere.
