#!/bin/bash
# GPU queue #2 on the GPU cluster (feedback round): waits for E4 partA,
# then W1 (3-way on cham/sq-filt) -> W5 (label-free inits) ->
# W3 (GAT-sep rerun for paired test) -> W2 (E1b/E2 cham-filt) ->
# W2p (PyG small-graph robustness).
set -u
VENV=/home/sky/prat/heterophilous_venv/bin/python
CFGDIR=/home/sky/prat/configs2
OUT=/home/sky/prat/results
HG=/home/sky/prat/heterophilous-graphs
mkdir -p "$OUT" "$CFGDIR"
export WANDB_MODE=disabled

echo "=== waiting for E4 partA to finish ($(date -u +%H:%M:%S)) ==="
while pgrep -f "e4_runner.py" > /dev/null; do sleep 180; done

cd "$HG"

echo "=== W1: 3-way ablation on chameleon/squirrel-filtered ($(date -u +%H:%M:%S)) ==="
for d in chameleon_filtered squirrel_filtered; do
  case $d in
    chameleon_filtered) DS="chameleon-filtered";;
    squirrel_filtered) DS="squirrel-filtered";;
  esac
  base="$CFGDIR/baseline_${d}.yaml"
  sed "s/init_type: signature/init_type: ones/" "$base" > "$CFGDIR/${d}_pos.yaml"
  { cat "$base"; echo "freeze_metric: true"; } > "$CFGDIR/${d}_fixed.yaml"
  for v in sig pos fixed; do
    case $v in
      sig) cfg="$base";;
      pos) cfg="$CFGDIR/${d}_pos.yaml";;
      fixed) cfg="$CFGDIR/${d}_fixed.yaml";;
    esac
    echo "--- [$DS $v] ($(date -u +%H:%M:%S)) ---"
    $VENV train_single_config.py --dataset "$DS" --config-yaml "$cfg" \
      --output-yaml "$OUT/${d}_${v}.yaml" --final-eval-splits 10 \
      --eval-every 1 --patience 2000 > "$OUT/${d}_${v}.log" 2>&1
  done
done

echo "=== W5: label-free inits (identity, kmeans) ($(date -u +%H:%M:%S)) ==="
for pair in "roman-empire roman_empire /home/sky/prat/autoresearch_framework/tasks/prat_platonov/baseline_roman_empire.yaml" \
            "chameleon-filtered chameleon_filtered $CFGDIR/baseline_chameleon_filtered.yaml"; do
  set -- $pair
  DS=$1; d=$2; cfg=$3
  for kind in identity kmeans; do
    echo "--- [$DS $kind] ($(date -u +%H:%M:%S)) ---"
    $VENV /home/sky/prat/labelfree_init_eval.py --dataset "$DS" \
      --config-yaml "$cfg" --kind "$kind" \
      --out "$OUT/labelfree_${d}_${kind}.json" \
      > "$OUT/labelfree_${d}_${kind}.log" 2>&1
  done
done

echo "=== W3: GAT-sep rerun for paired test ($(date -u +%H:%M:%S)) ==="
for DS in roman-empire tolokers; do
  echo "--- [GAT-sep $DS] ($(date -u +%H:%M:%S)) ---"
  $VENV train.py --dataset "$DS" --model GAT-sep --name "GATsep_rerun_${DS}" \
    --num_runs 10 --device cuda:0 > "$OUT/gatsep_${DS}.log" 2>&1 \
    || echo "GAT-sep $DS FAILED (see log)"
done

echo "=== W2: E1b + E2 on chameleon-filtered ($(date -u +%H:%M:%S)) ==="
for cond in "frac 0.10" "frac 0.25" "noise 0.10" "noise 0.30"; do
  set -- $cond
  kind=$1; val=$2
  echo "--- [cham-filt $kind=$val] ($(date -u +%H:%M:%S)) ---"
  $VENV /home/sky/prat/noisy_init_eval.py --dataset chameleon-filtered \
    --config-yaml "$CFGDIR/baseline_chameleon_filtered.yaml" \
    --kind "$kind" --val "$val" \
    --out "$OUT/noisyinit_chamfilt_${kind}${val}.json" \
    > "$OUT/noisyinit_chamfilt_${kind}${val}.log" 2>&1
done
$VENV /home/sky/prat/metric_evolution.py --dataset chameleon-filtered \
  --config-yaml "$CFGDIR/baseline_chameleon_filtered.yaml" \
  --out "$OUT/evolution_chamfilt.json" > "$OUT/evolution_chamfilt.log" 2>&1

echo "=== W2p: PyG small-graph robustness (texas, cornell) ($(date -u +%H:%M:%S)) ==="
$VENV /home/sky/prat/pyg_small_robust.py > "$OUT/pyg_small_robust.log" 2>&1

echo "QUEUE2 ALL DONE ($(date -u +%H:%M:%S))"
