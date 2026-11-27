# TODO v2

Date: 2026-11-27. Static audit only: docs read against code, configs and folders; the three test files that need no Isaac ran (8 passed). No sim, no training, no replay was run, so none of the replay numbers below were re-measured. Nothing is committed.
Value / cost: H = high, M = medium, L = low. "Retrain" means it needs an overnight run on a quiet machine.

## Ranked

| # | Item | Value | Cost | Retrain | Notes |
|---|---|---|---|---|---|
| 1 | Fix documentation claims that the code contradicts | H | L | no | See "Claims vs code". Most important: the summaries say pushes were used in training, but no exported checkpoint saw a push. Also missing files, missing checkpoints and contradictory turning claims. |
| 2 | Resample the command during an episode, and widen it | H | L | yes (then) | `mujoco_env.py:_reset_idx` draws one `lin_vel_x` and one `ang_vel_z` per episode and holds them for the full 20 s; `lin_vel_y` is always 0 even though it is in the observation. The README itself says holding a command is out of distribution for the Isaac wide checkpoint. Max forward command is 0.2 m/s (the Isaac "best" checkpoint is trained on 0.02 to 0.08 only). Resample every few seconds, include lateral, add some standing (zero) commands, and raise the top speed. |
| 3 | Add push and domain randomization to training, in both sims | H | M | yes | Isaac: `OP3WalkEasyEnvCfg` sets `push_robot = None` and every final stage inherits it; `OP3FlatEnvCfg` also removes `add_base_mass` and `base_com`. MuJoCo env has no pushes, no friction/mass/latency/noise randomization (only +/-0.02 rad joint reset noise). Reintroduce OP3-scaled values (the inherited +/-5 kg is bigger than the 3.147 kg robot), then replay with the same push the demo uses. |
| 4 | Per-joint torque, velocity and position limits that match the hardware | M | M | yes | See "Torque and limits". All 20 joints are XM430-W350, so one torque value is defensible here (unlike the other biped), but the value is wrong and nothing else is limited. |
| 5 | Sim2sim parity check plus the known gait defects | M | M | partly | Run `scripts/compare_physics_parity.py` style checks for joint range, damping/armature and friction between the two sims, then work on the two known defects: positive yaw bias (also at zero command) and left/right contact asymmetry. |

## Claims vs code

| Claim | What the code/files show |
|---|---|
| `TECHNICAL_SUMMARY.md`, `FINAL_REPORT.md`: "randomized pushes during training" (Recovery) | `op3_env_cfg.py` line 543: `push_robot = None` in `OP3WalkEasyEnvCfg`; `OP3WalkEasyRebalanced...`, `OP3WalkTinyForward...LowUndesiredContact` inherit it. The MuJoCo env has no push code at all. `push_robot` appears in the file only as `= None` (lines 458 and 543); the `Recovery` and `DangerZone` stages inherit that, so no Isaac stage turns pushes on. The stage chain was read, not the checkpoints' own saved configs. |
| README: push recovery demonstrated | `push_torso()` applies 25 N for 5 substeps of 0.002 s = 0.25 N s on a 3.147 kg robot, about 0.08 m/s of velocity change. That is small next to a 0.2 m/s command; "minor perturbation" is fair, "push recovery" overstates it, and the checkpoint was never trained on pushes. |
| README/FINAL_REPORT: read `STAGE3_PPO_SMOKE_TEST.md`, `STAGE4_PPO_TRAINING.md`; `robot_cfg` and `checkpoints/README.md` cite it for evidence | Neither file exists in the repo (README says "local history only"). The 23/24, 91.0% / 78.2%, 127/128, 104/128 and 102/128 numbers therefore have no in-repo evidence trail. |
| `RL_BIPEDAL_LOCOMOTION_CANDIDATE_TASK.md`: turning "Validated" on the wide Isaac checkpoint | `FINAL_REPORT.md` says that validation "became stale after the checkpoint was promoted", and README says turning is weak with a positive yaw bias on that same checkpoint (+0.0579 rad/s at zero command). The task doc also points to README "Submission checklist" tables that do not exist. |
| `benchmarks/README.md`: do not promote a checkpoint unless it beats the baseline | 3 of 4 benchmark cases point to files that are not in the repo (`checkpoints/op3_walk_best.pt`, `logs/op3_walk_easy_rebalanced/model_11149.pt`, `logs/..._rollout48/model_11800.pt`); `outputs/` does not exist. `test_checkpoint_benchmark_config.py` passes anyway because it never checks that paths exist. None of the exported checkpoints is in a benchmark case. |
| README: "Isaac numeric replay ... stage `walk_tiny_forward_low_undesired_contact`" | That stage is a hard-coded 0.02 to 0.08 m/s command; the README admits it looks stationary. 127/128 survival is at near-standing speed. |
| Checkpoint numbers (23/24, 127/128, 104/128) | Not re-measured here. `checkpoints/README.md` says MuJoCo had 1 fall in 24 rollouts. |

## Torque and limits

- `op3_robot_cfg.py`: `effort_limit_sim = 5.0` for all 20 joints, same for the MuJoCo `forcerange="-5 5"`. Source is the ROBOTIS MuJoCo menagerie model, not the servo.
- Every OP3 joint is a Dynamixel XM430-W350 ([arXiv 2204.03897](https://arxiv.org/html/2204.03897v4)). ROBOTIS lists stall torque 3.8 N m at 11.1 V, 4.1 N m at 12 V, 4.8 N m at 14.8 V ([XM430-W350 docs](https://emanual.robotis.com/docs/en/dxl/x/xm430-w350/)), and says real output is closer to the performance graph than to stall. So 5.0 N m is above stall at 12 V; the sim is stronger than the robot. Real continuous torque is lower still. Try 4.1 or lower and see if the gait survives.
- The provided URDF says `effort="1000" velocity="100"` for every joint (placeholder), so the URDF cannot be used to check the torque; the limit has to come from the servo.
- No velocity limit in either sim (XM430 no-load speed is the real bound); no-load speed was not checked in this audit.
- Position limits differ between sims: the MuJoCo `op3.xml` has no joint `range` at all, while the Isaac URDF gives +/-0.9 pi with a 0.9 soft factor. A policy trained in MuJoCo can use joint angles Isaac clips. Add real ranges to both.
- Torque tracking exists (`torque_clip_fraction`, `max_abs_applied_torque` in the benchmark metrics) but no result is shown in the docs.

## Not done / next to try
- `tests/test_op3_env_cfg.py` needs `isaacsim`, so it cannot run on this machine; 8 tests in the other three files pass.
- Add a test that every benchmark `checkpoint` path exists, or mark cases as optional.
- After items 2 and 3, retrain and replay with the same push as the demo and a held command.
- Folders `op3-bipedal-rl.old-diverged-*`, `op3_bipedal_submission`, `op3-submission`, `robotis-op3`, `robotis_op3_bipedal_candidate_task` were not touched.

## Prepared 2026-11-27 (items 2 and 3, MuJoCo track only, not yet trained)
- `op3_rl/mujoco_env.py`: new options `command_resample_s`, `lin_vel_y_range`, `push_interval_s`, `push_force_range`, `push_duration_s`. All default to the old behaviour (checked: same observations and rewards as the previous file with a fixed seed), so existing checkpoints and replay scripts are unchanged. Pushes are a horizontal force on the torso held for 0.1 s (10 to 30 N = 1 to 3 N s, about 0.3 to 1 m/s on 3.1 kg), much stronger than the 0.25 N s demo push.
- `scripts/train_ppo_mujoco.py`: matching flags, plus `--additional_iterations` (a loaded checkpoint carries iteration 59999, so `--max_iterations` alone would do nothing).
- Tests: `tests/test_mujoco_env_randomization.py` (old rule holds, resampling above 0.2 m/s with lateral and yaw, push really reaches MuJoCo and moves the robot).
- `scripts/train_op3_mujoco_watchdog.sh`: warm start from `op3_walk_mujoco_best.pt`, 1500 iterations, 8 envs, command x -0.2..0.35; stops on disk < 12 GB, MemAvailable < 1500 MB for 60 s or 5 GB output; replays new and old checkpoint and writes `~/retrain_op3/summary.md`. It refuses to start until `~/retrain_clip11/summary_control.md` exists (or `START_NOW=1`).
- Not yet known: iteration speed and whether the warm start keeps walking under pushes; the first replay summary will say.

## Short run result and environment changes (2026-11-27)
- Short run (1500 extra iterations, 8 envs, about 3 min): stopped one iteration early by the swap check (SwapFree 899 MB < 1024 MB), checkpoint `logs/op3_mujoco_resample_push_20261127/model_61498.pt`. Replay without pushes, x command -0.2..0.2: 0/8 falls for both new and old; tracking about the same (new a little slower on some envs). x command 0.25..0.35: 8/8 fall for both, so neither can walk above 0.2 m/s yet. The old checkpoint in `checkpoints/` was not touched. Details: `~/retrain_op3/summary.md`.
- `scripts/train_op3_mujoco_long_watchdog.sh`: 20000 iterations, push strength ramped 0.2x to 1.0x over the first half (`push_ramp_steps`), same stops plus swap, keeps last 3 checkpoints and every 5000th, then scores the kept checkpoints under pushes, copies the best to `best_by_replay.pt`, and replays it against the old one with and without pushes into `~/retrain_op3/summary_long.md`. `scripts/replay_validate_mujoco.py` got `--push_*` flags (default off).
- Changes to the machine: `tensorboard 2.21.0` (plus grpcio, protobuf, markdown, werkzeug, tensorboard-data-server) installed with pip into `~/op3-bipedal-rl/.venv`, because `rsl_rl` imports it for logging; numpy stays 1.26.0, torch 2.7.0. Both watchdog scripts now run the repo `.venv` python, since the system-wide `rsl_rl` has a newer API (`KeyError: 'actor'`). `logs/` and `~/retrain_op3/` are new output folders. `SETUP.md` / README pip lines do not list tensorboard; add it.
- Note: the policy's action noise std is only 0.04 after the warm start, so exploration under pushes is small. If the long run does not adapt, raise the std after loading.
