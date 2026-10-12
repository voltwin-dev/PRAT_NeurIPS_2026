#!/bin/bash
# the GPU cluster: wait for E7 multi-seed to finish, then run E4 synthetic
# baselines (Figs. 2 and 5 with GPR-GNN/BernNet/H2GCN).
set -u
PY=/home/sky/prat/heterophilous_venv/bin/python
echo "=== waiting for E7 ($(date -u +%H:%M:%S)) ==="
while ! grep -q "E7 MULTISEED ALL DONE" /home/sky/e7_after_e5.log 2>/dev/null; do
  # bail out if the E7 wrapper died without finishing
  if ! pgrep -f "e7_after""_e5.sh" > /dev/null; then
    if ! grep -q "E7 MULTISEED ALL DONE" /home/sky/e7_after_e5.log 2>/dev/null; then
      echo "E7 wrapper gone without DONE; starting E4 anyway ($(date -u +%H:%M:%S))"
      break
    fi
  fi
  sleep 180
done
echo "=== starting E4 ($(date -u +%H:%M:%S)) ==="
cd /home/sky/prat/PRAT_private
$PY /home/sky/e4_runner.py
echo "E4 WRAPPER DONE ($(date -u +%H:%M:%S))"
