#!/bin/bash
# Queue 5 (additional experiments, team-feedback round). Single A100, strictly sequential.
#  1) Q-GCN Cornell/Texas diagnostic          (is the GCN-identical number degenerate?)
#  2) measured compute for PRAT / GAT / GT    (a reviewer overhead request)
#  3) MLP on the eight standard benchmarks    (graph-agnostic reference)
#  4) initialization controls                 (a reviewer Q1 causal closure)
#  5) ACM-GCN on the eight standard benchmarks(a reviewer named model)
#  6) CPGNN on the synthetic study            (compatibility-matrix control)
set -u
PYH=/home/sky/prat/heterophilous_venv/bin/python
OUT=/home/sky/prat/results
export WANDB_MODE=disabled
cd /home/sky/prat

echo "########## QUEUE5 START $(date -u +%F' '%H:%M:%S) UTC ##########"

echo "=== [1] Q-GCN Cornell/Texas diagnostic $(date -u +%H:%M:%S) ==="
$PYH qgcn_cornell_texas_diag.py > "$OUT/qgcn_diag.log" 2>&1
tail -3 "$OUT/qgcn_diag.log"

echo "=== [2] compute profile $(date -u +%H:%M:%S) ==="
$PYH e12_compute_profile.py > "$OUT/e12_compute_profile.log" 2>&1
tail -8 "$OUT/e12_compute_profile.log"

echo "=== [3] MLP HPO $(date -u +%H:%M:%S) ==="
cd /home/sky/prat/PRAT_private/experiments/benchmark_data
$PYH hyperparams_tuning.py --models MLP \
  --datasets cornell texas chameleon squirrel film cora citeseer pubmed \
  --n_trials 30 --val_splits 3 --n_eval_splits 10 --save_prefix e8_mlp \
  > "$OUT/e8_mlp.log" 2>&1
tail -3 "$OUT/e8_mlp.log"

echo "=== [4] initialization controls $(date -u +%H:%M:%S) ==="
cd /home/sky/prat
bash e10_init_controls.sh > "$OUT/e10_init_controls.log" 2>&1
tail -5 "$OUT/e10_init_controls.log"

echo "=== [5] ACM-GCN HPO $(date -u +%H:%M:%S) ==="
cd /home/sky/prat/PRAT_private/experiments/benchmark_data
$PYH hyperparams_tuning.py --models ACMGCN \
  --datasets cornell texas chameleon squirrel film cora citeseer pubmed \
  --n_trials 30 --val_splits 3 --n_eval_splits 10 --save_prefix e8_acmgcn \
  > "$OUT/e8_acmgcn.log" 2>&1
tail -3 "$OUT/e8_acmgcn.log"

echo "=== [6] CPGNN synthetic $(date -u +%H:%M:%S) ==="
cd /home/sky/prat
$PYH e11_cpgnn_synthetic.py > "$OUT/e11_cpgnn_synthetic.log" 2>&1
tail -5 "$OUT/e11_cpgnn_synthetic.log"

echo "########## QUEUE5 ALL DONE $(date -u +%F' '%H:%M:%S) UTC ##########"
