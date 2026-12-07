# PRAT on the Platonov benchmarks

PRAT on the seven heterophilic datasets of [Platonov et al. (ICLR 2023)](https://arxiv.org/abs/2302.11640), adapted from their official DGL code (https://github.com/yandex-research/heterophilous-graphs) with the PRAT module added (`modules.py:PRATModule`).

## Setup

```bash
conda env create -f environment.yml
conda activate gnn
```

Download the `.npz` files from the [Platonov repository](https://github.com/yandex-research/heterophilous-graphs#datasets) into `data/` next to `train.py`.

## Usage

Run from this directory. Each dataset uses its 10 predefined splits.

```bash
python train.py --dataset roman-empire --model PRAT
python train.py --dataset minesweeper --model PRAT --hidden_dim <dim> --lr <lr>   # set hyperparameters
python train.py --dataset roman-empire --model PRAT_pos   # ablation (Table 13); also PRAT_fixed
```

## License

`datasets.py`, `model.py`, `modules.py`, `train.py`, `utils.py` and `environment.yml` are copied or adapted from the official implementation of Platonov et al., Copyright (c) 2023-present Yandex Research, under the MIT License. The original notice is in `LICENSE` in this directory and applies to the portions derived from that code. The PRAT additions (`PRATModule` in `modules.py`, its registration in `model.py`, and the signature estimation and PRAT options in `train.py`) are SolverX's and are covered by the SolverX Non-Commercial Research License in the root `LICENSE`.
