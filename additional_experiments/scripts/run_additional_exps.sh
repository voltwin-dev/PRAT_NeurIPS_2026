#!/bin/bash
# Chain driver for PRAT additional experiments E1a -> E2 -> E1b -> E7.
# Single A100; sequential. All outputs under /root/prat_pos_results/.
set -u
VENV=/root/heterophilous_venv/bin/python
CFGDIR=/root/autoresearch_framework/tasks/prat_platonov
OUT=/root/prat_pos_results
cd /root/heterophilous-graphs
export WANDB_MODE=disabled

echo "=== E1a sig_stability ($(date -u +%H:%M:%S)) ==="
$VENV /root/sig_stability.py > "$OUT/sig_stability.log" 2>&1

echo "=== E2 metric evolution ($(date -u +%H:%M:%S)) ==="
$VENV /root/metric_evolution.py --dataset roman-empire \
  --config-yaml "$CFGDIR/baseline_roman_empire.yaml" \
  --out "$OUT/evolution_roman_empire.json" > "$OUT/evolution_roman.log" 2>&1
$VENV /root/metric_evolution.py --dataset tolokers \
  --config-yaml "$CFGDIR/baseline_tolokers.yaml" \
  --out "$OUT/evolution_tolokers.json" > "$OUT/evolution_tolokers.log" 2>&1

echo "=== E1b noisy/sparse-init accuracy ($(date -u +%H:%M:%S)) ==="
for d in roman_empire tolokers; do
  case $d in
    roman_empire) DS="roman-empire";;
    tolokers) DS="tolokers";;
  esac
  for cond in "frac 0.10" "frac 0.25" "noise 0.10" "noise 0.30"; do
    set -- $cond
    kind=$1; val=$2
    tag="${d}_${kind}${val}"
    echo "--- [$tag] ($(date -u +%H:%M:%S)) ---"
    $VENV /root/noisy_init_eval.py --dataset "$DS" \
      --config-yaml "$CFGDIR/baseline_${d}.yaml" \
      --kind "$kind" --val "$val" \
      --out "$OUT/noisyinit_${tag}.json" > "$OUT/noisyinit_${tag}.log" 2>&1
  done
done

echo "=== E7 multi-seed (seeds 123, 7) ($(date -u +%H:%M:%S)) ==="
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
echo "additional experiments EXPS ALL DONE ($(date -u +%H:%M:%S))"
