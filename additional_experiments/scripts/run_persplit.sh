#!/bin/bash
# Per-split signature re-run of the matched PRAT configurations.
#
# Every Platonov run so far estimated the signature once from split 0's training labels and reused
# it for all ten splits. This re-run re-estimates it from the current split's training labels, which
# is what Sec. 3.2 describes. Configurations are byte-identical to the matched run, and so are the
# evaluation flags, so the only change is where the initialization comes from.
set -u
VENV=/home/sky/prat/heterophilous_venv/bin/python
CFG=/home/sky/prat/persplit
OUT=/home/sky/prat/results/persplit
mkdir -p "$OUT"
cd /home/sky/prat/heterophilous-graphs
export WANDB_MODE=disabled

run () {  # dataset cfg_stem
  local ds=$1 stem=$2
  echo "--- [$ds] start $(date -u +%H:%M:%S) ---"
  $VENV train_single_config.py --dataset "$ds" --config-yaml "$CFG/cfg_persplit_${stem}.yaml" \
    --output-yaml "$OUT/${stem}_persplit.yaml" \
    --final-eval-splits 10 --eval-every 1 --patience 2000 --per-split-signature \
    > "$OUT/${stem}_persplit.log" 2>&1
  grep -E "^test_metric_(mean|std)" "$OUT/${stem}_persplit.yaml" || echo "  [no output yaml]"
  echo "--- [$ds] done $(date -u +%H:%M:%S) ---"
}

# The two indefinite benchmarks first, since they carry the sign-conditional claim.
run roman-empire       roman_empire
run chameleon-filtered chameleon_filtered
run squirrel-filtered  squirrel_filtered
run tolokers           tolokers
run minesweeper        minesweeper
run amazon-ratings     amazon_ratings
run questions          questions

echo "PERSPLIT ALL DONE $(date -u +%H:%M:%S)"
