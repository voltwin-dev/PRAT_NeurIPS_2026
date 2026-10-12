# PRAT on Platonov 7-Dataset Heterophilic Benchmark

Training scripts for evaluating PRAT (and the full Platonov baseline suite) on
the seven heterophilic node-classification datasets introduced / curated by
[Platonov et al., ICLR 2023, "A critical look at the evaluation of GNNs under
heterophily"](https://arxiv.org/abs/2302.11640).

This directory is adapted from Platonov's official DGL codebase
(https://github.com/yandex-research/heterophilous-graphs), extended with a
PRAT module (`modules.py:PRATModule`).

HPO scripts are deliberately **not** included here — only the training drivers
needed to reproduce a single configuration on each dataset.

## Datasets

| Dataset             | Type       | Nodes  | Edges    | Classes | Split protocol           |
|---------------------|------------|--------|----------|---------|--------------------------|
| chameleon-filtered  | (filtered) | 890    | 8.85k    | 5       | 10 predefined splits     |
| squirrel-filtered   | (filtered) | 2.22k  | 65.7k    | 5       | 10 predefined splits     |
| roman-empire        | new        | 22.7k  | 32.9k    | 18      | 10 predefined splits     |
| amazon-ratings      | new        | 24.5k  | 93.0k    | 5       | 10 predefined splits     |
| minesweeper         | new        | 10.0k  | 39.4k    | 2 (AUC) | 10 predefined splits     |
| tolokers            | new        | 11.8k  | 519k     | 2 (AUC) | 10 predefined splits     |
| questions           | new        | 48.9k  | 153k     | 2 (AUC) | 10 predefined splits     |

All seven `.npz` data files are downloadable from the original Platonov repo
linked above; place them under `data/`.

## Files

| File | Purpose |
|------|---------|
| `datasets.py` | DGL `Dataset` wrapper that loads the `.npz` files + the 10 predefined train/val/test splits. |
| `model.py`    | Top-level `Model` class (selects the appropriate module based on `--model`). |
| `modules.py`  | All node-level modules. PRAT is `PRATModule` (≈ line 236). The Platonov baselines (ResNet, GCN, SAGE, GAT, GAT-sep, GT, GT-sep) are in the same file. |
| `utils.py`    | `Logger`, lr-scheduler with warmup, parameter-group splitter (used for weight-decay exclusion on biases / norms). |
| `train.py`    | Main training driver. Reads CLI args, runs `--num_runs` independent seeds across the 10 predefined splits, dumps `args.yaml` + `metrics.yaml` per experiment to `experiments/<dataset>/<run-name>/`. |
| `train_single_config.py` | Single-config evaluator used by the autoresearch HPO loop (returns `val_metric` and `test_metric` mean ± std for one HP setting). Uses 5 splits by default; pass `PRAT_FINAL_EVAL_SPLITS=10` for the final 10-split evaluation reported in the paper. |
| `run_prat.sh` | Fair-comparison launcher: PRAT with Platonov default capacity (hidden=512, lr=3e-5, dropout=0.2) on filtered chameleon / squirrel + the new 5 datasets. Skips already-completed `experiments/<dataset>/PRAT_*` directories with 10 finished runs. |
| `run_prat_remaining.sh` | Catches up on PRAT runs that did not finish (per (dataset, num_layers) tuple). |
| `run_all_remaining.sh`  | Same idea but covers all model types, not just PRAT. |
| `run_remaining.py`      | Python orchestrator equivalent of `run_all_remaining.sh` (cleaner restart logic). |
| `scripts/run_all_experiments.sh` | Verbatim Platonov sweep: every (model × num_layers × {SGC features / adjacency features / neither}) combination across all 7 datasets. |
| `environment.yml`       | conda environment file (torch 2.4 + dgl 2.4 on cu118). |

## Quick start

```bash
# 1. Create env
conda env create -f environment.yml
conda activate heterophilous

# 2. Download datasets to ./data/  (npz files from yandex-research/heterophilous-graphs)
mkdir -p data
# (place the 7 .npz files here)

# 3. Single PRAT run on one dataset
python train.py \
  --dataset roman-empire \
  --model PRAT \
  --num_layers 5 \
  --hidden_dim 512 \
  --num_heads 8 \
  --hidden_dim_multiplier 1 \
  --dropout 0.2 \
  --lr 3e-4 \
  --weight_decay 0.0 \
  --num_steps 1000 \
  --num_runs 10

# 4. Evaluate the best config from autoresearch (5 splits by default)
PRAT_EVAL_EVERY=1 PRAT_PATIENCE=2000 \
  python train_single_config.py \
    --dataset amazon-ratings \
    --config-yaml /path/to/baseline_amazon_ratings.yaml

# 5. Final 10-split evaluation for the paper
PRAT_FINAL_EVAL_SPLITS=10 PRAT_EVAL_EVERY=1 PRAT_PATIENCE=2000 \
  python train_single_config.py \
    --dataset amazon-ratings \
    --config-yaml /path/to/baseline_amazon_ratings.yaml
```

## Reported results (10-split mean ± std)

The configurations actually used to obtain the paper Table 4 numbers are
recorded in the autoresearch baseline yamls. Headline results:

| Dataset         | PRAT (ours)      | Platonov 1st              | Δ vs 1st  |
|-----------------|------------------|---------------------------|-----------|
| roman-empire    | **90.08 ± 0.62** | GAT-sep 88.75 ± 0.41      | **+1.33** |
| amazon-ratings  | **53.78 ± 0.66** | SAGE 53.63 ± 0.39         | **+0.15** |
| minesweeper     | 92.24 ± 0.68     | GAT-sep 93.91 ± 0.35      | −1.67     |
| tolokers        | **85.04 ± 0.48** | GAT-sep 83.78 ± 0.43      | **+1.26** |
| questions       | 78.04 ± 1.19     | FSGNN 78.86 ± 0.92        | −0.82     |

(Filtered chameleon / squirrel results are in the main paper text — both
within standard error of Platonov's reported best.)

## Reproducibility notes

- Validation-based early stopping uses the per-step val metric; the test
  number reported is at the val-best step, averaged over the 10 predefined
  splits. This matches the Platonov protocol (their Section 3 / Table 4).
- For the autoresearch HPO loop, set `PRAT_EVAL_EVERY=1` so every step is a
  candidate for "val-best step" — this is what Platonov's official code does
  internally and is necessary to match their reported best test on
  amazon-ratings / minesweeper / questions.
- All experiments here use `seed=0..num_runs-1` for the model RNG, but the
  data split is the i-th predefined split (no random resplitting).

## License

`datasets.py`, `model.py`, `modules.py`, `train.py`, `utils.py`, `environment.yml` and
`scripts/run_all_experiments.sh` are copied or adapted from the official implementation of
Platonov et al. (https://github.com/yandex-research/heterophilous-graphs), Copyright (c)
2023-present Yandex Research, released under the MIT License. The original copyright and
permission notice is in `LICENSE` in this directory and continues to apply to the portions
derived from that code. The PRAT additions in these files, and the remaining files in this
directory, are covered by the license of this repository.
