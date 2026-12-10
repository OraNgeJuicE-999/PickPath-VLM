#!/usr/bin/env bash
# Step 1: run the full collection (configs/data.yaml) as N parallel processes, then merge.
#   bash scripts/collect_parallel.sh 8            # 8 processes -> data/v0
# Each process gets its own seed range and output dir (data/v0_parts/pK); merge_datasets.py joins them.
set -euo pipefail
N=${1:-8}
TOTAL=${TOTAL:-600}                 # scenes in total (level mix from configs/data.yaml)
OUT=${OUT:-data/v0}
BASE=${BASE:-1000}
LOG=${LOG:-collect}                 # log name prefix (logs/${LOG}_pK.log); set e.g. LOG=collect_v1 to keep old logs
PER=$(( (TOTAL + N - 1) / N ))
mkdir -p "${OUT}_parts" logs
for k in $(seq 0 $((N - 1))); do
  PYTHONPATH=. python3 -m vlm_jetracer.data.collect --n "$PER" --base-seed $((BASE + k * 10000)) \
      --out "${OUT}_parts/p$k" > "logs/${LOG}_p$k.log" 2>&1 &
done
wait
PYTHONPATH=. python3 scripts/merge_datasets.py --out "$OUT" "${OUT}_parts"/p*
echo "merged -> $OUT (logs in logs/${LOG}_p*.log)"
