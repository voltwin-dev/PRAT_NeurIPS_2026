#!/bin/bash
# the GPU cluster: wait for the running E5 sweep to finish, then run
# E7 multi-seed (seeds 123, 7 x 5 Platonov datasets) sequentially.
set -u
VENV=/home/sky/prat/heterophilous_venv/bin/python
CFGDIR=/home/sky/prat/autoresearch_framework/tasks/prat_platonov
OUT=/home/sky/prat/results
mkdir -p "$OUT"
cd /home/sky/prat/heterophilous-graphs
export WANDB_MODE=disabled

echo "=== waiting for E5 to finish ($(date -u +%H:%M:%S)) ==="
while pgrep -f "hyperparams_tuning.py" > /dev/null; do
  sleep 120
done
echo "=== E5 finished; starting E7 multi-seed ($(date -u +%H:%M:%S)) ==="

declare -A NPZ=( [tolokers]=tolokers [questions]=questions [roman-empire]=roman_empire [amazon-ratings]=amazon_ratings [minesweeper]=minesweeper )
for seed in 123 7; do
  for d in tolokers questions roman-empire amazon-ratings minesweeper; do
    base="$CFGDIR/baseline_${NPZ[$d]}.yaml"
    cfg="$OUT/cfg_${NPZ[$d]}_seed${seed}.yaml"
    sed "s/^seed: .*/seed: ${seed}/" "$base" > "$cfg"
    echo "--- [$d seed=$seed] ($(date -u +%H:%M:%S)) ---"
    $VENV train_single_config.py --dataset "$d" --config-yaml "$cfg" \
      --output-yaml "$OUT/${NPZ[$d]}_sig_seed${seed}.yaml" \
      --final-eval-splits 10 --eval-every 1 --patience 2000 \
      > "$OUT/${NPZ[$d]}_sig_seed${seed}.log" 2>&1
  done
done
echo "E7 MULTISEED ALL DONE ($(date -u +%H:%M:%S))"
