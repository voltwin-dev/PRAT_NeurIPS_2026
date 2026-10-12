#!/bin/bash
# Run remaining PRAT experiments that haven't completed yet
set -e
cd "$(dirname "$0")"

echo "=========================================="
echo "  PRAT Remaining Experiments"
echo "=========================================="

# squirrel-filtered L=2
echo "--- squirrel-filtered, num_layers=2 ---"
python train.py --dataset squirrel-filtered --model PRAT --num_layers 2 \
  --hidden_dim 512 --lr 3e-5 --dropout 0.2 --num_runs 10

# chameleon-filtered L=3
echo "--- chameleon-filtered, num_layers=3 ---"
python train.py --dataset chameleon-filtered --model PRAT --num_layers 3 \
  --hidden_dim 512 --lr 3e-5 --dropout 0.2 --num_runs 10

# squirrel-filtered L=3
echo "--- squirrel-filtered, num_layers=3 ---"
python train.py --dataset squirrel-filtered --model PRAT --num_layers 3 \
  --hidden_dim 512 --lr 3e-5 --dropout 0.2 --num_runs 10

# chameleon-filtered L=4
echo "--- chameleon-filtered, num_layers=4 ---"
python train.py --dataset chameleon-filtered --model PRAT --num_layers 4 \
  --hidden_dim 512 --lr 3e-5 --dropout 0.2 --num_runs 10

# squirrel-filtered L=4
echo "--- squirrel-filtered, num_layers=4 ---"
python train.py --dataset squirrel-filtered --model PRAT --num_layers 4 \
  --hidden_dim 512 --lr 3e-5 --dropout 0.2 --num_runs 10

# chameleon-filtered L=5
echo "--- chameleon-filtered, num_layers=5 ---"
python train.py --dataset chameleon-filtered --model PRAT --num_layers 5 \
  --hidden_dim 512 --lr 3e-5 --dropout 0.2 --num_runs 10

# squirrel-filtered L=5
echo "--- squirrel-filtered, num_layers=5 ---"
python train.py --dataset squirrel-filtered --model PRAT --num_layers 5 \
  --hidden_dim 512 --lr 3e-5 --dropout 0.2 --num_runs 10

echo ""
echo "=========================================="
echo "  All fair comparison runs complete!"
echo "=========================================="
