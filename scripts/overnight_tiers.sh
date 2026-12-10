#!/bin/bash
# Overnight chain (runs without Claude): wait for hard collection -> start medium collection ->
# process hard (merge, label, split, build) -> wait for medium -> process medium.
# usage: setsid nohup bash scripts/overnight_tiers.sh > logs/overnight_tiers.log 2>&1 &
cd /home/itri/jetracer_nav/vlm_jetracer
PY=/home/itri/miniforge3/envs/pickpath/bin/python
export PYTHONPATH=.

wait_pids() {  # wait until every process in logs/pids/$1_p*.pid has exited
  while ps -p "$(cat logs/pids/$1_p*.pid | paste -sd,)" >/dev/null 2>&1; do sleep 120; done
  echo "$(date '+%F %T') $1 collection finished"
  for f in logs/isaac_collect_$1_p*.log; do
    echo "  $f: $(grep -cE '^\[ *[0-9]+\]' $f) scenes | $(grep -E '^done|Traceback|RuntimeError' $f | tail -1)"
  done
}

process() {  # $1 = tier, rest = --keep values
  t=$1; shift
  echo "$(date '+%F %T') processing $t"
  set -x
  $PY scripts/merge_datasets.py --out data/isaac_${t}_v0 data/isaac_${t}_v0_parts/p* &&
  $PY -m vlm_jetracer.data.label --config configs/data_isaac_${t}.yaml &&
  $PY -m vlm_jetracer.data.split --config configs/data_isaac_${t}.yaml &&
  $PY scripts/build_vlm_dataset.py --data data/isaac_${t}_v0 --tier $t --keep "$@" --report results/isaac_tiers/$t
  rc=$?
  set +x
  echo "$(date '+%F %T') $t done (exit $rc)"
}

wait_pids hard
bash scripts/launch_isaac_parts.sh configs/data_isaac_medium.yaml medium 250 410000 10000 0 1 2 3
process hard easy=0.12 stop=0.55 only_stop=0.1
wait_pids medium
process medium easy=0.6 stop=0.8 only_stop=0.3
echo "$(date '+%F %T') ALL DONE"
