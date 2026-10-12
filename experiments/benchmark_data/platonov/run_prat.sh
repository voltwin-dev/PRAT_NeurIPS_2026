#!/bin/bash
# PRAT on Platonov's filtered datasets — Fair comparison
# (A) Fair comparison: same settings as Platonov (hidden=512, lr=3e-5, dropout=0.2)
# Skips already-completed experiments (checks experiments/ dir for 10-run results)
set -e
cd "$(dirname "$0")"

echo "=========================================="
echo "  PRAT Fair Comparison on Filtered Datasets"
echo "=========================================="

is_done() {
    local dataset="$1"
    local ds_dir="experiments/${dataset}"
    # Find the latest PRAT_XX dir and check if it has 10 runs
    local latest=$(ls -d "${ds_dir}"/PRAT_* 2>/dev/null | sort -V | tail -1)
    if [ -n "$latest" ] && [ -f "$latest/metrics.yaml" ]; then
        local runs=$(grep "num runs" "$latest/metrics.yaml" | grep -o '[0-9]*')
        if [ "$runs" = "10" ]; then
            local mean=$(grep "test accuracy mean" "$latest/metrics.yaml" | head -1)
            echo "  SKIP (already done: $mean)"
            return 0
        fi
    fi
    return 1
}

for layers in 1 2 3 4 5; do
  echo ""
  echo "--- chameleon-filtered, num_layers=$layers ---"
  if ! is_done "chameleon-filtered"; then
    python train.py --dataset chameleon-filtered --model PRAT --num_layers $layers \
      --hidden_dim 512 --lr 3e-5 --dropout 0.2 --num_runs 10
  fi

  echo ""
  echo "--- squirrel-filtered, num_layers=$layers ---"
  if ! is_done "squirrel-filtered"; then
    python train.py --dataset squirrel-filtered --model PRAT --num_layers $layers \
      --hidden_dim 512 --lr 3e-5 --dropout 0.2 --num_runs 10
  fi
done

echo ""
echo "=========================================="
echo "  All fair comparison runs complete!"
echo "=========================================="
