# PRAT — Pseudo-Riemannian Attention Network

Reference implementation of **PRAT**, a graph attention model with a learnable indefinite metric tensor for node classification on heterophilic graphs.


## Repository layout

```
models/
  prat.py                        PRAT layer + signature eigenvalue computation
  model.py                       PRATModel + 11 paper baselines (GCN, SAGE, GIN, GAT, GATv2, ScaledDot, CPGNN, FAGCN, BernNet, GPR-GNN, H2GCN)
  <baseline>.py                  one file per baseline conv layer (scaled_dot, cpgnn, fagcn, bernnet, gprgnn, h2gcn)
experiments/
  benchmark_data/                8-dataset standard benchmark suite
    data.py                      Dataset preparation
    exp.py                       Main experiment driver (CLI + YAML config)
    platonov/                    DGL-based pipeline for the 7-dataset Platonov benchmark
  synthetic_data/
    homophily_exp.py             Sweep across synthetic graphs of varying homophily
    signature_exp.py             Graph-signature-controlled synthetic experiments
utils/
  utils.py                       Shared training/eval helpers
```

## Installation

```bash
# 1. Install PyTorch first (matches your CUDA / OS, see https://pytorch.org)
# 2. Then the remaining packages:
pip install -r requirements.txt
```

The `experiments/benchmark_data/platonov/` subsuite uses DGL (with its own `environment.yml`); the main 8-dataset benchmark (`experiments/benchmark_data/exp.py`) uses PyTorch Geometric.

## Quick start

```bash
# Run PRAT on the 8 standard benchmarks with default hyperparameters
python experiments/benchmark_data/exp.py --datasets cora citeseer pubmed cornell texas chameleon squirrel film

# Override hyperparameters via CLI
python experiments/benchmark_data/exp.py --datasets cornell --nhid 128 --lr 1e-3 --weight-decay 0

# Or via YAML (per-dataset or flat layout)
python experiments/benchmark_data/exp.py --datasets cornell --config-yaml my_config.yaml
```


## Platonov benchmark

`experiments/benchmark_data/platonov/` is adapted from the official DGL implementation of [Platonov et al. (ICLR 2023)](https://github.com/yandex-research/heterophilous-graphs) and extended with PRAT. See its [README](experiments/benchmark_data/platonov/README.md) for usage.

## License

This repository is released under the **MIT License** (see `LICENSE`).

### Third-party code

`experiments/benchmark_data/platonov/` contains files copied or adapted from the official implementation of [Platonov et al. (ICLR 2023)](https://github.com/yandex-research/heterophilous-graphs), Copyright (c) 2023-present Yandex Research, released under the MIT License. The original copyright and permission notice is kept in [`experiments/benchmark_data/platonov/LICENSE`](experiments/benchmark_data/platonov/LICENSE) and continues to apply to the portions derived from that code. Each such file names its origin in its first lines. The license of this repository applies to the PRAT additions.

### Datasets

PRAT loads several public datasets through PyTorch Geometric / DGL. Each dataset retains its original license:

| Dataset                                | Source / License                                                                                                       |
|----------------------------------------|------------------------------------------------------------------------------------------------------------------------|
| Cora, Citeseer, PubMed (Planetoid)     | [Yang et al. 2016](https://github.com/kimiyoung/planetoid) — MIT License                                               |
| Texas, Cornell (WebKB)                 | [WebKB project, CMU](http://www.cs.cmu.edu/afs/cs.cmu.edu/project/theo-11/www/wwkb) — research use                     |
| Chameleon, Squirrel (MUSAE)            | [Rozemberczki et al. 2021](https://github.com/benedekrozemberczki/MUSAE) — GPL-3.0                                     |
| Actor (film)                           | [Tang & Sun 2009](https://github.com/graphdml-uiuc-jlu/geom-gcn) — research use                                        |
| Heterophilous Graphs (filtered + new)  | [Platonov et al. 2023](https://github.com/yandex-research/heterophilous-graphs) — MIT License                          |

The MUSAE / Wikipedia Network datasets (Chameleon, Squirrel) are GPL-3.0; if you redistribute them alongside this code, that subset must comply with GPL-3.0. The PRAT code itself is MIT and does not reuse any GPL source.
