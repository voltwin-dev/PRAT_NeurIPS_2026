#!/bin/bash
# Queue 9: what remains after the initialization controls.
#   CPGNN on the synthetic study, then the Q-GCN search on the two WebKB graphs,
#   then the compute profile (which needs the GPU to itself).
set -u
PYH=/home/sky/prat/heterophilous_venv/bin/python
OUT=/home/sky/prat/results
export WANDB_MODE=disabled
echo "waiting for the initialization controls $(date -u +%H:%M:%S)"
while ! grep -q "E10 INIT CONTROLS ALL DONE" "$OUT/e10_init_controls.log" 2>/dev/null; do sleep 120; done

echo "=== CPGNN synthetic $(date -u +%H:%M:%S) ==="
cd /home/sky/prat
$PYH e11_cpgnn_synthetic.py > "$OUT/e11_cpgnn_synthetic.log" 2>&1
tail -5 "$OUT/e11_cpgnn_synthetic.log"

echo "=== Q-GCN WebKB search $(date -u +%H:%M:%S) ==="
$PYH qgcn_webkb_tune.py > "$OUT/qgcn_webkb_tune.log" 2>&1
tail -4 "$OUT/qgcn_webkb_tune.log"

echo "=== compute profile $(date -u +%H:%M:%S) ==="
$PYH e12_compute_profile.py > "$OUT/e12_compute_profile.log" 2>&1
tail -8 "$OUT/e12_compute_profile.log"
echo "QUEUE9 DONE $(date -u +%H:%M:%S)"
