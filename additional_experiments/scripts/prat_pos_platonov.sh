#!/bin/bash
set -u
cd /root/heterophilous-graphs
VENV=/root/heterophilous_venv/bin/python
CFGDIR=/root/autoresearch_framework/tasks/prat_platonov
OUT=/root/prat_pos_results
mkdir -p "$OUT"
export WANDB_MODE=disabled
# display-name -> npz/config basename
declare -A NPZ=( [tolokers]=tolokers [questions]=questions [roman-empire]=roman_empire [amazon-ratings]=amazon_ratings [minesweeper]=minesweeper )
for d in tolokers questions roman-empire amazon-ratings minesweeper; do
  base="$CFGDIR/baseline_${NPZ[$d]}.yaml"
  echo "=== [$d] signature ($(date -u +%H:%M:%S)) ==="
  $VENV train_single_config.py --dataset "$d" --config-yaml "$base" \
    --output-yaml "$OUT/${NPZ[$d]}_sig.yaml" --final-eval-splits 10 --eval-every 1 --patience 2000 \
    > "$OUT/${NPZ[$d]}_sig.log" 2>&1
  pos="$OUT/${NPZ[$d]}_pos_cfg.yaml"
  sed "s/init_type: signature/init_type: ones/" "$base" > "$pos"
  echo "=== [$d] ones/PRAT_pos ($(date -u +%H:%M:%S)) ==="
  $VENV train_single_config.py --dataset "$d" --config-yaml "$pos" \
    --output-yaml "$OUT/${NPZ[$d]}_pos.yaml" --final-eval-splits 10 --eval-every 1 --patience 2000 \
    > "$OUT/${NPZ[$d]}_pos.log" 2>&1
done
echo "ALL DONE ($(date -u +%H:%M:%S))"
