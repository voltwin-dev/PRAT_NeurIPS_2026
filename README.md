# PRAT: Pseudo-Riemannian Attention Network

Code for *Learning Pseudo-Riemannian Manifolds for Heterophilic Graphs via Graph Signature* (NeurIPS 2026).

## Installation

Install PyTorch for your CUDA version (https://pytorch.org), then:

```bash
pip install -r requirements.txt
```

## Usage

```bash
# Standard benchmarks (8 datasets, PyTorch Geometric)
python experiments/benchmark_data/exp.py --models PRAT_sig
python experiments/benchmark_data/exp.py --models PRAT_sig --nhid <dim> --lr <lr>   # set hyperparameters
python experiments/benchmark_data/exp.py --models PRAT_sig --config-yaml my_config.yaml

# Synthetic graphs
python experiments/synthetic_data/homophily_exp.py
python experiments/synthetic_data/signature_exp.py
```

The Platonov benchmarks (7 datasets, DGL) are in `experiments/benchmark_data/platonov/`; see its [README](experiments/benchmark_data/platonov/README.md).

## License

This repository is released under the **MIT License** (see `LICENSE`).

`experiments/benchmark_data/platonov/` includes code adapted from [Platonov et al. (ICLR 2023)](https://github.com/yandex-research/heterophilous-graphs), Copyright (c) 2023-present Yandex Research, under the MIT License. Its original notice is kept in `experiments/benchmark_data/platonov/LICENSE` and applies to those portions. The baselines in `models/` credit the official code of each method in their file headers, and portions adapted from that code remain subject to its original terms; FAGCN's official code is under the Apache License 2.0, included in `models/FAGCN_LICENSE`.

Datasets keep their original licenses:

| Dataset | Source / License |
|---|---|
| Cora, Citeseer, PubMed (Planetoid) | [Yang et al. 2016](https://github.com/kimiyoung/planetoid), MIT License |
| Texas, Cornell (WebKB) | [WebKB project, CMU](http://www.cs.cmu.edu/afs/cs.cmu.edu/project/theo-11/www/wwkb), research use |
| Chameleon, Squirrel (MUSAE) | [Rozemberczki et al. 2021](https://github.com/benedekrozemberczki/MUSAE), GPL-3.0 |
| Actor (film) | [Tang & Sun 2009](https://github.com/graphdml-uiuc-jlu/geom-gcn), research use |
| Heterophilous Graphs (filtered + new) | [Platonov et al. 2023](https://github.com/yandex-research/heterophilous-graphs), MIT License |
