#!/bin/bash
# Run ALL remaining PRAT experiments sequentially with --verbose (no tqdm)
set -e
cd /workspace/heterophilous-graphs

check_done() {
    local dataset="$1" layers="$2"
    for d in experiments/"$dataset"/PRAT_*; do
        [ -d "$d" ] || continue
        [ -f "$d/args.yaml" ] || continue
        [ -f "$d/metrics.yaml" ] || continue
        local l=$(grep "num_layers" "$d/args.yaml" | awk '{print $2}')
        local r=$(grep "num runs" "$d/metrics.yaml" | grep -o '[0-9]*')
        if [ "$l" = "$layers" ] && [ "$r" = "10" ]; then
            return 0
        fi
    done
    return 1
}

run_one() {
    local dataset="$1" layers="$2"
    if check_done "$dataset" "$layers"; then
        echo "[SKIP] $dataset L=$layers (already done)"
        return
    fi
    echo "[RUN] $dataset L=$layers"
    python train.py --dataset "$dataset" --model PRAT --num_layers "$layers" \
        --hidden_dim 512 --lr 3e-5 --dropout 0.2 --num_runs 10 --verbose
    echo "[DONE] $dataset L=$layers"
}

# Run ALL layer configs (skip logic handles already-completed ones)
for layers in 1 2 3 4 5; do
    run_one "chameleon-filtered" "$layers"
    run_one "squirrel-filtered" "$layers"
done

echo ""
echo "=== All fair comparison runs complete! ==="
