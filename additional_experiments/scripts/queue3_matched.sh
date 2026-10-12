#!/bin/bash
# Queue 3 on the GPU cluster.
#  A) Validate our GT / GT-sep PyG ports against Platonov's published numbers
#     on datasets where those numbers exist (chameleon-filtered, roman-empire).
#     Published (Platonov 2023 Table 4): cham-filt GT 38.87, GT-sep 40.31;
#     roman-empire GT 86.51, GT-sep 87.32.
#  B) Matched-budget standard-benchmark table: PRAT and every new baseline at
#     the SAME Optuna budget (50 trials, the budget the paper's own sweep used),
#     same search space, same 10 splits.
set -u
PY=/home/sky/prat/heterophilous_venv/bin/python
cd /home/sky/prat/PRAT_private/experiments/benchmark_data

echo "=== A) port validation vs published Platonov numbers ($(date -u +%H:%M:%S)) ==="
$PY hyperparams_tuning.py --models GT GTsep --datasets chameleon-filtered roman-empire \
  --n_trials 20 --val_splits 3 --n_eval_splits 10 --save_prefix portcheck \
  > /home/sky/prat/results/portcheck.log 2>&1

echo "=== B) matched-budget 50-trial sweep, PRAT + new baselines ($(date -u +%H:%M:%S)) ==="
$PY hyperparams_tuning.py --models PRAT_sig MLP GT GTsep \
  --datasets cornell texas chameleon squirrel film cora citeseer pubmed \
  --n_trials 50 --val_splits 3 --n_eval_splits 10 --save_prefix matched50 \
  > /home/sky/prat/results/matched50.log 2>&1

echo "QUEUE3 ALL DONE ($(date -u +%H:%M:%S))"
