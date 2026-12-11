#!/bin/bash
# Dedicated test sets (decided 2026-12-11): medium_test then hard_test, 4 x 100 scenes each, new seeds,
# equal scenes per category. Then merge, label, split (all "test"), build VLM samples with the SAME
# difficulty filter as the tier, and check that no scene also appears in the tier's training data.
# usage: setsid nohup bash scripts/collect_test_sets.sh > logs/collect_test_sets.log 2>&1 < /dev/null &
cd /home/itri/jetracer_nav/vlm_jetracer
PY=/home/itri/miniforge3/envs/pickpath/bin/python
export PYTHONPATH=.

wait_pids() {  # wait until every process in logs/pids/$1_p*.pid has exited
  while ps -p "$(cat logs/pids/$1_p*.pid | paste -sd,)" >/dev/null 2>&1; do sleep 60; done
  echo "$(date '+%F %T') $1 collection finished"
  for f in logs/isaac_collect_$1_p*.log; do
    echo "  $f: $(grep -cE '^\[ *[0-9]+\]' $f) scenes | $(grep -E '^done|Traceback|RuntimeError' $f | tail -1)"
  done
}

process() {  # $1 = tier (medium | hard), rest = --keep values of that tier
  t=$1; shift
  d=data/isaac_${t}_test
  echo "$(date '+%F %T') processing ${t}_test"
  set -x
  $PY scripts/merge_datasets.py --out $d data/isaac_${t}_test_v0_parts/p* &&
  $PY -m vlm_jetracer.data.label --config configs/data_isaac_${t}_test.yaml &&
  $PY -m vlm_jetracer.data.split --config configs/data_isaac_${t}_test.yaml &&
  $PY scripts/build_vlm_dataset.py --data $d --tier $t --splits test --keep "$@" --report results/isaac_tiers/${t}_test
  rc=$?
  set +x
  # leakage check: no test scene hash may exist in the tier's own dataset
  $PY - "$d" "data/isaac_${t}_v0" <<'EOF'
import json, sys
a = set(json.load(open(sys.argv[1] + "/splits/scenes.json"))["test"])
b = {h for v in json.load(open(sys.argv[2] + "/splits/scenes.json")).values() for h in v}
print(f"leakage check: {len(a)} test scenes, {len(a & b)} shared with {sys.argv[2]}")
EOF
  echo "$(date '+%F %T') ${t}_test done (exit $rc)"
}

bash scripts/launch_isaac_parts.sh configs/data_isaac_medium_test.yaml medium_test 100 610000 10000 0 1 2 3
wait_pids medium_test
bash scripts/launch_isaac_parts.sh configs/data_isaac_hard_test.yaml hard_test 100 650000 10000 0 1 2 3
process medium easy=0.6 stop=0.8 only_stop=0.3
wait_pids hard_test
process hard easy=0.12 stop=0.55 only_stop=0.1
echo "$(date '+%F %T') ALL DONE"
