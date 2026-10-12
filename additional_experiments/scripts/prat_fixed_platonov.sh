#!/bin/bash
set -u
cd /root/heterophilous-graphs
VENV=/root/heterophilous_venv/bin/python
CFGDIR=/root/autoresearch_framework/tasks/prat_platonov
OUT=/root/prat_pos_results
export WANDB_MODE=disabled
declare -A NPZ=( [tolokers]=tolokers [questions]=questions [roman-empire]=roman_empire [amazon-ratings]=amazon_ratings [minesweeper]=minesweeper )
for d in tolokers questions roman-empire amazon-ratings minesweeper; do
  echo "=== [$d] fixed ($(date -u +%H:%M:%S)) ==="
  $VENV train_single_config.py --dataset "$d" --config-yaml "$CFGDIR/baseline_${NPZ[$d]}_fixed.yaml" \
    --output-yaml "$OUT/${NPZ[$d]}_fixed.yaml" --final-eval-splits 10 --eval-every 1 --patience 2000 \
    > "$OUT/${NPZ[$d]}_fixed.log" 2>&1
done
echo "ALL DONE ($(date -u +%H:%M:%S))"
