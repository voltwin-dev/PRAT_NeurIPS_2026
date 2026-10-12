#!/bin/bash
# Queue 7: after queue6 finishes, re-run the compute profile (it needs the GPU
# to itself for the timings to mean anything).
set -u
PYH=/home/sky/prat/heterophilous_venv/bin/python
OUT=/home/sky/prat/results
export WANDB_MODE=disabled
echo "waiting for queue6 $(date -u +%H:%M:%S)"
while ! grep -q "QUEUE6 DONE" "$OUT/queue6.log" 2>/dev/null; do sleep 120; done
echo "=== compute profile $(date -u +%H:%M:%S) ==="
cd /home/sky/prat
$PYH e12_compute_profile.py > "$OUT/e12_compute_profile.log" 2>&1
tail -10 "$OUT/e12_compute_profile.log"
echo "QUEUE7 DONE $(date -u +%H:%M:%S)"
