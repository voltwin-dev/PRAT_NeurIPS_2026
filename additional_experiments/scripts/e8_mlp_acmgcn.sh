#!/bin/bash
# E8: the graph-agnostic baseline (MLP) and the channel-domain model ACM-GCN
# (ACM-GCN), on the eight standard benchmarks under the budget every other
# added baseline used: 30 Optuna trials over the paper's search space,
# validation selection on 3 splits, final evaluation on all 10.
set -u
PY=/home/sky/prat/heterophilous_venv/bin/python
cd /home/sky/prat/PRAT_private/experiments/benchmark_data
export WANDB_MODE=disabled

echo "=== MLP ($(date -u +%H:%M:%S)) ==="
$PY hyperparams_tuning.py \
  --models MLP \
  --datasets cornell texas chameleon squirrel film cora citeseer pubmed \
  --n_trials 30 --val_splits 3 --n_eval_splits 10 --save_prefix e8_mlp \
  > /home/sky/prat/results/e8_mlp.log 2>&1
echo "MLP done ($(date -u +%H:%M:%S))"

echo "=== ACM-GCN ($(date -u +%H:%M:%S)) ==="
$PY hyperparams_tuning.py \
  --models ACMGCN \
  --datasets cornell texas chameleon squirrel film cora citeseer pubmed \
  --n_trials 30 --val_splits 3 --n_eval_splits 10 --save_prefix e8_acmgcn \
  > /home/sky/prat/results/e8_acmgcn.log 2>&1
echo "E8 ALL DONE ($(date -u +%H:%M:%S))"
