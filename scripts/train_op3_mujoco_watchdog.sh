#!/bin/bash
# Short MuJoCo fine-tune of the OP3 walk checkpoint with command resampling (max 0.35 m/s, lateral and yaw) and
# random torso pushes. Warm start: checkpoints/op3_walk_mujoco_best.pt (same 72-obs/20-action shape).
# Watchdog: stop cleanly if disk free < 12 GB, SwapFree < 1 GB, MemAvailable < 1500 MB for 60 s, or the output dir passes 5 GB.
# Pruning: keep the last 3 numbered checkpoints. After the run ends or stops: replay-validate the new and the old
# checkpoint on the same commands and write summary.md.
#
# START GUARD: this refuses to run unless the quadruped control run has finished (~/retrain_clip11/summary_control.md
# exists) or START_NOW=1 is set on purpose. Memory and swap are tight while a quadruped trainer runs.
R=${R:-/home/asimov/retrain_op3}
REPO=/home/asimov/op3-bipedal-rl
EXP=${EXP:-op3_mujoco_resample_push_20261127}
LOGD=$REPO/logs/$EXP
BASE=$REPO/checkpoints/op3_walk_mujoco_best.pt
ITERS=${ITERS:-1500}
ENVS=${ENVS:-8}
PY=$REPO/.venv/bin/python3   # the README venv: system-wide rsl_rl is a newer API (KeyError: actor)
PROG=$R/progress.log
if [ ! -f /home/asimov/retrain_clip11/summary_control.md ] && [ "${START_NOW:-0}" != "1" ]; then
  echo "refusing to start: ~/retrain_clip11/summary_control.md does not exist yet (set START_NOW=1 to override)"; exit 3
fi
cd $REPO
mkdir -p $LOGD $R
say() { echo "$(date '+%F %T') $*" >> $PROG; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
say "start exp=$EXP iters=$ITERS envs=$ENVS warm start=$BASE"
setsid nice -n 19 $PY scripts/train_ppo_mujoco.py --num_envs $ENVS --experiment_name $EXP \
  --checkpoint $BASE --additional_iterations $ITERS --obs_normalization \
  --lin_vel_x_range -0.2 0.35 --lin_vel_y_range -0.1 0.1 --ang_vel_z_range -0.3 0.3 \
  --command_resample_s 4 --push_interval_s 3 --push_force_range 10 30 --push_duration_s 0.1 \
  > $R/train.out 2>&1 &
TP=$!
echo $TP > $R/train.pid
say "train pid=$TP"
lowmem=0; reason=""; tick=0
stop_train() {
  say "STOP requested: $reason"
  kill -INT $TP 2>/dev/null
  for i in $(seq 12); do kill -0 $TP 2>/dev/null || return; sleep 5; done
  kill -TERM $TP 2>/dev/null; sleep 10; kill -KILL $TP 2>/dev/null
}
while kill -0 $TP 2>/dev/null; do
  sleep 15; tick=$((tick+1))
  d=$(df --output=avail -BG / | tail -1 | tr -dc 0-9)
  m=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
  sw=$(awk '/SwapFree/{print int($2/1024)}' /proc/meminfo)
  if [ "$sw" -lt 1024 ]; then reason="SwapFree ${sw}MB < 1024MB"; stop_train; break; fi
  if [ "$d" -lt 12 ]; then reason="disk free ${d}G < 12G"; stop_train; break; fi
  if [ "$m" -lt 1500 ]; then lowmem=$((lowmem+15)); else lowmem=0; fi
  if [ $lowmem -ge 60 ]; then reason="MemAvailable ${m}MB < 1500MB for 60s"; stop_train; break; fi
  ls -1 $LOGD/model_*.pt 2>/dev/null | sort -t_ -k2 -n | head -n -3 | xargs -r rm -f
  du_gb=$(du -s --block-size=1G $LOGD | cut -f1)
  if [ "$du_gb" -ge 5 ]; then reason="output dir ${du_gb}G >= 5G cap"; stop_train; break; fi
  if [ $((tick % 12)) -eq 0 ]; then   # every 3 minutes
    ck=$(ls -1 $LOGD/model_*.pt 2>/dev/null | sort -t_ -k2 -n | tail -1 | xargs -r basename)
    last=$(grep -E "Learning iteration|Mean reward|Mean episode length" $R/train.out | tail -3 | tr -s ' ' ' ' | tr '\n' ' ')
    say "alive disk=${d}G mem=${m}MB swapfree=${sw}MB out=${du_gb}G ckpt=$ck $last"
  fi
done
wait $TP 2>/dev/null; rc=$?
say "train ended rc=$rc ${reason:+(stopped: $reason)}"
NEW=$(ls -1 $LOGD/model_*.pt 2>/dev/null | sort -t_ -k2 -n | tail -1)
if [ -z "$NEW" ]; then say "no checkpoint to evaluate"; exit 1; fi
say "eval new=$NEW old=$BASE"
for spec in "-0.2 0.2" "0.25 0.35"; do
  tag=$(echo $spec | tr ' ' '_')
  for which in new old; do
    ck=$NEW; [ $which = old ] && ck=$BASE
    nice -n 19 $PY scripts/replay_validate_mujoco.py --checkpoint $ck --num_envs 8 --steps 1000 --seed 1000 \
      --lin_vel_x_range $spec --ang_vel_z_range -0.3 0.3 --obs_normalization > $R/replay_${which}_${tag}.out 2>&1
  done
done
{
  echo "# OP3 MuJoCo fine-tune with command resampling and pushes vs op3_walk_mujoco_best.pt"
  echo
  echo "Warm start from the old checkpoint, $ITERS extra iterations, $ENVS envs. Training commands: x -0.2..0.35, y -0.1..0.1, yaw -0.3..0.3, redrawn every 4 s; torso pushes 10-30 N for 0.1 s about every 3 s${reason:+. Run stopped early: $reason}."
  echo "Replay: 8 envs x 1000 steps, seed 1000, held command, no pushes, deterministic policy. New checkpoint: $NEW"
  for spec in "-0.2 0.2" "0.25 0.35"; do
    tag=$(echo $spec | tr ' ' '_')
    for which in new old; do
      echo; echo "## x range [$spec], $which"; echo '```'
      grep -E "fell during|commanded forward|mean achieved fwd|net x disp|foot contact" $R/replay_${which}_${tag}.out || echo "no result (see replay_${which}_${tag}.out)"
      echo '```'
    done
  done
} > $R/summary.md
say "summary written $R/summary.md"
