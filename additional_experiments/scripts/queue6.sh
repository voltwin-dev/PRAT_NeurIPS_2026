#!/bin/bash
# Queue 6: waits for queue5 to finish, then gives Q-GCN the same kind of search
# the other added baselines received on the two WebKB graphs.
set -u
PYH=/home/sky/prat/heterophilous_venv/bin/python
OUT=/home/sky/prat/results
export WANDB_MODE=disabled
PID=$(cat /home/sky/prat/queue5.pid)
echo "waiting for queue5 (pid $PID) $(date -u +%H:%M:%S)"
while kill -0 "$PID" 2>/dev/null; do sleep 120; done
echo "=== Q-GCN WebKB tuning $(date -u +%H:%M:%S) ==="
cd /home/sky/prat
$PYH qgcn_webkb_tune.py > "$OUT/qgcn_webkb_tune.log" 2>&1
tail -4 "$OUT/qgcn_webkb_tune.log"
echo "QUEUE6 DONE $(date -u +%H:%M:%S)"
