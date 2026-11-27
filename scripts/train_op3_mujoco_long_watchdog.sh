#!/bin/bash
# Longer OP3 MuJoCo run: same warm start as train_op3_mujoco_watchdog.sh, 20000 more iterations, push strength ramped
# from 0.2x to 1.0x of 10-30 N over the first half (ramp counted in env.step() calls, 24 per iteration).
# Watchdog: disk free < 12 GB, SwapFree < 1 GB, MemAvailable < 1500 MB for 60 s, or output dir >= 5 GB => clean stop.
# Pruning: last 3 checkpoints + every 5000th iteration. At the end: replay every kept checkpoint under pushes, pick the
# one with fewest falls (ties: latest) as logs/<exp>/best_by_replay.pt, then replay best vs old with and without pushes.
# Nothing here writes to checkpoints/ - the old checkpoints stay as they are.
# START GUARD: needs the short run's ~/retrain_op3/summary.md (so two trainers never overlap) or START_NOW=1.
R=${R:-/home/asimov/retrain_op3}
REPO=/home/asimov/op3-bipedal-rl
EXP=op3_mujoco_push_curriculum_20261127
LOGD=$REPO/logs/$EXP
BASE=$REPO/checkpoints/op3_walk_mujoco_best.pt
PY=$REPO/.venv/bin/python3
ITERS=${ITERS:-20000}
RAMP=${RAMP:-240000}
ENVS=${ENVS:-8}
PROG=$R/progress_long.log
if [ ! -f $R/summary.md ] && [ "${START_NOW:-0}" != "1" ]; then
  echo "refusing to start: $R/summary.md (short run replay) does not exist yet"; exit 3
fi
cd $REPO
mkdir -p $LOGD $R
say() { echo "$(date '+%F %T') $*" >> $PROG; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
say "start exp=$EXP iters=$ITERS envs=$ENVS ramp_steps=$RAMP warm start=$BASE"
setsid nice -n 19 $PY scripts/train_ppo_mujoco.py --num_envs $ENVS --experiment_name $EXP \
  --checkpoint $BASE --additional_iterations $ITERS --obs_normalization \
  --lin_vel_x_range -0.2 0.35 --lin_vel_y_range -0.1 0.1 --ang_vel_z_range -0.3 0.3 \
  --command_resample_s 4 --push_interval_s 3 --push_force_range 10 30 --push_duration_s 0.1 \
  --push_ramp_steps $RAMP --push_ramp_start 0.2 > $R/train_long.out 2>&1 &
TP=$!
echo $TP > $R/train_long.pid
say "train pid=$TP"
lowmem=0; reason=""; tick=0
stop_train() {
  say "STOP requested: $reason"
  kill -INT $TP 2>/dev/null
  for i in $(seq 12); do kill -0 $TP 2>/dev/null || return; sleep 5; done
  kill -TERM $TP 2>/dev/null; sleep 10; kill -KILL $TP 2>/dev/null
}
prune() {   # keep last 3 numbered checkpoints and every 5000th iteration
  ls -1 $LOGD/model_*.pt 2>/dev/null | sort -t_ -k2 -n | head -n -3 | while read f; do
    n=$(basename $f .pt | sed 's/model_//'); [ $((n % 5000)) -eq 0 ] || rm -f $f
  done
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
  prune
  du_gb=$(du -s --block-size=1G $LOGD | cut -f1)
  if [ "$du_gb" -ge 5 ]; then reason="output dir ${du_gb}G >= 5G cap"; stop_train; break; fi
  if [ $((tick % 20)) -eq 0 ]; then   # every 5 minutes
    ck=$(ls -1 $LOGD/model_*.pt 2>/dev/null | sort -t_ -k2 -n | tail -1 | xargs -r basename)
    last=$(grep -E "Learning iteration|Mean reward|Mean episode length" $R/train_long.out | tail -3 | sed 's/\x1b\[[0-9;]*m//g' | tr -s ' ' ' ' | tr '\n' ' ')
    say "alive disk=${d}G mem=${m}MB swapfree=${sw}MB out=${du_gb}G ckpt=$ck $last"
  fi
done
wait $TP 2>/dev/null; rc=$?
say "train ended rc=$rc ${reason:+(stopped: $reason)}"
prune
CANDS=$(ls -1 $LOGD/model_*.pt 2>/dev/null | sort -t_ -k2 -n)
if [ -z "$CANDS" ]; then say "no checkpoint to evaluate"; exit 1; fi
replay() {  # replay <ckpt> <out> <x_min> <x_max> [push args...]
  ck=$1; out=$2; a=$3; b=$4; shift 4
  nice -n 19 $PY scripts/replay_validate_mujoco.py --checkpoint $ck --num_envs 8 --steps 1000 --seed 1000 \
    --lin_vel_x_range $a $b --ang_vel_z_range -0.3 0.3 --obs_normalization "$@" > $out 2>&1
}
PUSH="--push_interval_s 3 --push_force_range 10 30 --push_duration_s 0.1"
say "scoring candidates under pushes"
: > $R/candidates_long.txt
BEST=""; BESTF=999
for ck in $CANDS; do
  o=$R/cand_$(basename $ck .pt).out
  replay $ck $o -0.2 0.35 $PUSH
  f=$(grep -o "fell during rollout: [0-9]*" $o | grep -o "[0-9]*$"); f=${f:-999}
  echo "$(basename $ck) falls_under_push=$f/8" >> $R/candidates_long.txt
  if [ "$f" -le "$BESTF" ]; then BEST=$ck; BESTF=$f; fi    # sorted ascending, so ties go to the latest
done
cp $BEST $LOGD/best_by_replay.pt
say "best=$BEST falls=$BESTF; full replay new vs old"
for which in new old; do
  ck=$BEST; [ $which = old ] && ck=$BASE
  replay $ck $R/long_${which}_nopush_a.out -0.2 0.2
  replay $ck $R/long_${which}_nopush_b.out 0.25 0.35
  replay $ck $R/long_${which}_push.out -0.2 0.35 $PUSH
done
{
  echo "# OP3 20000-iteration push curriculum run vs op3_walk_mujoco_best.pt"
  echo
  echo "Warm start from the old checkpoint, up to $ITERS extra iterations (see progress_long.log for how far it got${reason:+; stopped early: $reason}), $ENVS envs. Training commands: x -0.2..0.35, y -0.1..0.1, yaw -0.3..0.3, redrawn every 4 s; torso pushes 10-30 N x 0.1 s about every 3 s, strength ramped 0.2x to 1.0x over the first $RAMP env steps."
  echo "Replay: 8 envs x 1000 steps, seed 1000, deterministic policy. 'push' rows use the full 10-30 N pushes about every 3 s. The old checkpoint was never trained on pushes."
  echo; echo "## Candidates scored under pushes (fewest falls wins, ties go to the latest)"; echo '```'; cat $R/candidates_long.txt; echo '```'
  echo; echo "Chosen: $(basename $BEST), copied to $LOGD/best_by_replay.pt. checkpoints/ was not touched."
  for case in "nopush_a:no push, x command -0.2..0.2" "nopush_b:no push, x command 0.25..0.35" "push:with pushes, x command -0.2..0.35"; do
    tag=${case%%:*}; label=${case#*:}
    for which in new old; do
      echo; echo "## $label, $which"; echo '```'
      grep -E "fell during|commanded forward|mean achieved fwd|net x disp|foot contact" $R/long_${which}_${tag}.out || echo "no result (see long_${which}_${tag}.out)"
      echo '```'
    done
  done
} > $R/summary_long.md
say "summary written $R/summary_long.md"
