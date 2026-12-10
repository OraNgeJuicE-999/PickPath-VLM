#!/usr/bin/env bash
# All v1 work in one go: sanity check, CMA-ES + baselines on v1, two SAC runs, evals.
# Launch:  setsid nohup bash scripts/run_v1_rl.sh > logs/v1_all.log 2>&1 &
cd /home/itri/jetracer_nav/vlm_jetracer
export PYTHONPATH=.
PY="conda run --no-capture-output -n pickpath python -u"
mkdir -p results/rl/v1 logs
date; echo "== sanity: v0 val rows inside v1 val tables"
$PY -c "
from vlm_jetracer.rl import tables, baselines as B
import numpy as np
a=tables.load('data/v0/tables/val.npz'); b=tables.load('data/v1/tables/val.npz')
ib={r:i for i,r in enumerate(b['record_ids'])}; idx=[ib[r] for r in a['record_ids']]
print('v0 val in v1 val:',len(idx),'obs equal',np.allclose(a['obs'],b['obs'][idx]),'true eq',(a['true_collides']==b['true_collides'][idx]).all())
for s in ['train','val','test']:
  t=tables.load(f'data/v1/tables/{s}.npz'); print(s,'records',len(t['mask']),'multi n',len(B.option_rows(t,2)))
"
date; echo "== CMA-ES on v1 train"
$PY scripts/tune_fixed_weights.py --tables_dir data/v1/tables --out results/rl/v1/fixed_weights.json
date; echo "== SAC v1 runs"
T="$PY scripts/train_weight_policy.py --steps 100000 --threads 4 --tables_dir data/v1/tables"
$T --run runs/sac_c1_v1_n64_pred_lr5 --net_arch 64 64 --obs_pred_table --lambda_lr 5 > logs/train_sac_c1_v1_n64_pred_lr5.log 2>&1
for sp in train val; do
  $PY scripts/eval_weight_policy.py --tables_dir data/v1/tables --fixed results/rl/v1/fixed_weights.json \
      --split $sp --policy runs/sac_c1_v1_n64_pred_lr5/best.zip --out_dir runs/sac_c1_v1_n64_pred_lr5/eval
done
date; echo "== second v1 run: fix 2 only (2x256, default rl.yaml)"
$T --run runs/sac_c1_v1_valstop > logs/train_sac_c1_v1_valstop.log 2>&1
for sp in train val; do
  $PY scripts/eval_weight_policy.py --tables_dir data/v1/tables --fixed results/rl/v1/fixed_weights.json \
      --split $sp --policy runs/sac_c1_v1_valstop/best.zip --out_dir runs/sac_c1_v1_valstop/eval
done
date; echo "v1_all done"
