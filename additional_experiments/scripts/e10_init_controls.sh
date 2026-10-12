#!/bin/bash
# E10: initialization controls that separate the two pieces of information the
# graph signature carries, its sign pattern and its magnitude spectrum.
#
#   abs_pos : |lambda| under the positive-definite constraint  (magnitudes only)
#   sign    : sign(lambda) at the uniform magnitude of PRAT_pos (signs only)
#   flip    : -lambda                                          (inverted inertia)
#   random  : same negative count, magnitudes drawn at the signature scale
#
# Run on the two benchmarks whose signature is indefinite and where the
# positive-definite constraint costs accuracy (roman-empire, chameleon-filtered).
set -u
VENV=/home/sky/prat/heterophilous_venv/bin/python
OUT=/home/sky/prat/results
CFG_ROMAN=/home/sky/prat/autoresearch_framework/tasks/prat_platonov/baseline_roman_empire.yaml
CFG_CHAM=/home/sky/prat/configs2/baseline_chameleon_filtered.yaml
cd /home/sky/prat/heterophilous-graphs
export WANDB_MODE=disabled

run () {  # dataset base_config tag init_type init_seed
  local ds=$1 base=$2 tag=$3 it=$4 sd=$5
  local cfg="$OUT/cfg_${tag}.yaml"
  sed -e "s/^init_type: .*/init_type: ${it}/" "$base" > "$cfg"
  echo "init_seed: ${sd}" >> "$cfg"
  echo "--- [$tag] $(date -u +%H:%M:%S) ---"
  $VENV train_single_config.py --dataset "$ds" --config-yaml "$cfg" \
    --output-yaml "$OUT/init_${tag}.yaml" \
    --final-eval-splits 10 --eval-every 1 --patience 2000 \
    > "$OUT/init_${tag}.log" 2>&1
  grep -E "^test_metric_(mean|std)" "$OUT/init_${tag}.yaml" || echo "  [no output yaml]"
}

echo "=== chameleon-filtered controls ($(date -u +%H:%M:%S)) ==="
for it in abs_pos sign flip; do run chameleon-filtered "$CFG_CHAM" "chamfilt_${it}" "$it" 0; done
for sd in 0 1 2; do run chameleon-filtered "$CFG_CHAM" "chamfilt_random${sd}" random "$sd"; done

echo "=== roman-empire controls ($(date -u +%H:%M:%S)) ==="
for it in abs_pos sign flip; do run roman-empire "$CFG_ROMAN" "roman_${it}" "$it" 0; done
for sd in 0 1 2; do run roman-empire "$CFG_ROMAN" "roman_random${sd}" random "$sd"; done

echo "E10 INIT CONTROLS ALL DONE ($(date -u +%H:%M:%S))"
