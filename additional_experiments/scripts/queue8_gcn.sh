#!/bin/bash
# Queue 8: GCN under the identical search budget, so the ACM-GCN gain over GCN
# that answers a reviewer's prediction question is measured inside one matched run.
set -u
PYH=/home/sky/prat/heterophilous_venv/bin/python
OUT=/home/sky/prat/results
export WANDB_MODE=disabled
echo "waiting for queue7 $(date -u +%H:%M:%S)"
while ! grep -q "QUEUE7 DONE" "$OUT/queue7.log" 2>/dev/null; do sleep 120; done
echo "=== GCN HPO $(date -u +%H:%M:%S) ==="
cd /home/sky/prat/PRAT_private/experiments/benchmark_data
$PYH hyperparams_tuning.py --models GCN \
  --datasets cornell texas chameleon squirrel film cora citeseer pubmed \
  --n_trials 30 --val_splits 3 --n_eval_splits 10 --save_prefix e8_gcn \
  > "$OUT/e8_gcn.log" 2>&1
tail -3 "$OUT/e8_gcn.log"
echo "QUEUE8 DONE $(date -u +%H:%M:%S)"
