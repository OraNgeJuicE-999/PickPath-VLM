#!/bin/bash
# usage: launch.sh <config> <tier> <n> <seed0> <seedstep> <parts...>
cd /home/itri/jetracer_nav/vlm_jetracer
cfg=$1; tier=$2; n=$3; s0=$4; step=$5; shift 5
for k in "$@"; do
  log=logs/isaac_collect_${tier}_p$k.log
  nohup ~/isaac_sim/bin/python3.12 -I scripts/isaac_run.py collect -- --config $cfg --n $n --base-seed $((s0 + k*step)) --out data/isaac_${tier}_v0_parts/p$k > $log 2>&1 &
  echo $! > logs/pids/${tier}_p$k.pid
  end=$(( $(date +%s) + 900 ))
  until grep -qE '^\[ *[0-9]+\]|Traceback' $log || [ $(date +%s) -gt $end ]; do sleep 5; done
  echo "$(date +%H:%M:%S) started $tier p$k: $(grep -E '^\[ *[0-9]+\]|RuntimeError' $log | head -1)"
done
