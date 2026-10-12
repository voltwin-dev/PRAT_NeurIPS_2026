#!/bin/bash
# Queue 4 on the GPU cluster: Q-GCN (Xiong et al. 2022) on the heterophilic
# suites, plus a slim harness-calibration diagnostic.
#
#  A) Q-GCN signature sweep. The paper reports several time dimensions t of
#     Q_beta^{s,t} (Sec 4.2); we sweep t in {1, 3, 32, 64} at hidden 64, i.e.
#     the near-Lorentzian end, an intermediate split, and the spherical end.
#     Same Optuna budget/search space/splits as our other added baselines.
#  B) Slim calibration: PRAT_sig in THIS harness on three datasets, to measure
#     how far this pipeline sits from the paper's reported Table 3 numbers.
set -u
PY=/home/sky/prat/heterophilous_venv/bin/python
cd /home/sky/prat/PRAT_private/experiments/benchmark_data

echo "=== A) Q-GCN sweep, heterophilic suite ($(date -u +%H:%M:%S)) ==="
$PY hyperparams_tuning.py \
  --models QGCN_t1 QGCN_t3 QGCN_t32 QGCN_t64 \
  --datasets cornell texas chameleon squirrel film \
  --n_trials 15 --val_splits 3 --n_eval_splits 10 --save_prefix qgcn_hetero \
  > /home/sky/prat/results/qgcn_hetero.log 2>&1

echo "=== A2) Q-GCN sweep, filtered pair ($(date -u +%H:%M:%S)) ==="
$PY hyperparams_tuning.py \
  --models QGCN_t1 QGCN_t3 QGCN_t32 QGCN_t64 \
  --datasets chameleon-filtered squirrel-filtered \
  --n_trials 15 --val_splits 3 --n_eval_splits 10 --save_prefix qgcn_filtered \
  > /home/sky/prat/results/qgcn_filtered.log 2>&1

echo "=== B) harness calibration: PRAT_sig, 3 datasets ($(date -u +%H:%M:%S)) ==="
$PY hyperparams_tuning.py --models PRAT_sig \
  --datasets cornell texas chameleon \
  --n_trials 50 --val_splits 3 --n_eval_splits 10 --save_prefix calib_prat \
  > /home/sky/prat/results/calib_prat.log 2>&1

echo "QUEUE4 ALL DONE ($(date -u +%H:%M:%S))"
