#!/bin/bash
# Rebuild the PRAT harness env on the GPU cluster (sky user, no /root).
set -eu
SRC=/mnt/blob/<staging>/critical/prat_env
WORK=/home/sky/prat
mkdir -p "$WORK"
cd "$WORK"
if [ ! -d "$WORK/heterophilous-graphs" ]; then
  echo "=== untar ($(date -u +%H:%M:%S)) ==="
  tar xzf "$SRC/prat_code_data.tar.gz" -C "$WORK"
fi
PY="$WORK/heterophilous_venv/bin/python"
if [ ! -x "$PY" ]; then
  echo "=== uv python 3.12 + venv ==="
  ~/.local/bin/uv python install 3.12
  ~/.local/bin/uv venv --python 3.12 "$WORK/heterophilous_venv"
fi
~/.local/bin/uv pip install --python "$PY" pip
echo "=== torch cu118 ($(date -u +%H:%M:%S)) ==="
"$PY" -m pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu118
echo "=== dgl cu118 ($(date -u +%H:%M:%S)) ==="
"$PY" -m pip install dgl==2.4.0+cu118 -f https://data.dgl.ai/wheels/torch-2.4/cu118/repo.html
echo "=== rest of freeze (filtered) ==="
grep -viE '^(torch|dgl|nvidia|triton|pip)' "$SRC/heterophilous_freeze.txt" > /tmp/freeze_rest.txt
"$PY" -m pip install -r /tmp/freeze_rest.txt
echo "=== smoke import ==="
cd "$WORK/heterophilous-graphs"
"$PY" -c 'import torch,dgl; print("torch",torch.__version__,"cuda",torch.cuda.is_available(),"| dgl",dgl.__version__)'
echo "SETUP DONE ($(date -u +%H:%M:%S))"
