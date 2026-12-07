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
python experiments/benchmark_data/exp.py --models PRAT_sig PRAT_pos PRAT_fixed   # ablation (Table 5)

# Synthetic graphs
python experiments/synthetic_data/homophily_exp.py
python experiments/synthetic_data/signature_exp.py
```

`PRAT_pos` keeps the learnable diagonal Λ (`D` in the code) positive definite, and `PRAT_fixed` freezes Λ at its signature initialization while the projections keep training.

The Platonov benchmarks (7 datasets, DGL) are in `experiments/benchmark_data/platonov/`; see its [README](experiments/benchmark_data/platonov/README.md).

## License & Patent Notice

- **Non-Commercial Research License & Third-Party Notice:** SolverX-authored code and paper checkpoints in this repository are released under the **SolverX Non-Commercial Research License** (see [LICENSE](./LICENSE)). Free academic reproduction, modification, follow-on research, and paper publication are welcome. Third-party benchmarks, baselines, and backbone modules (including Platonov/Yandex under MIT and FAGCN under Apache-2.0) retain their respective original licenses and copyrights in their directories; SolverX claims no ownership over such third-party components.
- **Commercial Use Restrictions:** Any commercial deployment, paid API/service, customer project use, or commercial distribution of models directly trained, fine-tuned, or distilled using SolverX’s core training modules or weights requires a **prior written commercial agreement** with SolverX.
- **Patent Pending:** Aspects of PRAT are the subject of a pending patent application owned by SolverX (**KR Patent Application No. 10-2026-0048376**; international/priority filings reserved). No commercial patent rights are granted by this repository.
- **Inquiries:** For academic questions or commercial licensing inquiries, please contact [`people@solverx.ai`](mailto:people@solverx.ai).

### Code provenance

| Path | Origin | Terms |
|---|---|---|
| `models/prat.py`, `models/model.py`, `models/scaled_dot.py`, `models/__init__.py`, `utils/`, `experiments/benchmark_data/data.py`, `experiments/benchmark_data/exp.py`, `experiments/synthetic_data/` | SolverX | SolverX Non-Commercial Research License ([LICENSE](./LICENSE)) |
| `experiments/benchmark_data/platonov/` | Adapted from the official code of [Platonov et al. (ICLR 2023)](https://github.com/yandex-research/heterophilous-graphs), Copyright (c) 2023-present Yandex Research. The PRAT additions (`PRATModule` in `modules.py`, its registration in `model.py`, and the signature estimation and PRAT options in `train.py`) are SolverX's. | MIT for the adapted code ([notice](experiments/benchmark_data/platonov/LICENSE)); SolverX license for the PRAT additions |
| `models/fagcn.py` | Adapted from the [official FAGCN code](https://github.com/bdy9527/FAGCN) (ported from DGL to PyTorch Geometric) | Apache License 2.0 ([copy](models/FAGCN_LICENSE)) |
| `models/bernnet.py`, `models/gprgnn.py` | Adapted from the official [BernNet](https://github.com/ivam-he/BernNet) and [GPR-GNN](https://github.com/jianhao2016/GPRGNN) code, credited in each file header | The upstream repositories publish no license file; SolverX claims no rights in the adapted portions |
| `models/cpgnn.py`, `models/h2gcn.py` | PyTorch reimplementations following the official TensorFlow code of [CPGNN](https://github.com/GemsLab/CPGNN) and [H2GCN](https://github.com/GemsLab/H2GCN), credited in each file header | The upstream repositories publish no license file; SolverX claims no rights in the original authors' code |

### Datasets

Datasets keep their original licenses:

| Dataset | Source / License |
|---|---|
| Cora, Citeseer, PubMed (Planetoid) | [Yang et al. 2016](https://github.com/kimiyoung/planetoid), MIT License |
| Texas, Cornell (WebKB) | [WebKB project, CMU](http://www.cs.cmu.edu/afs/cs.cmu.edu/project/theo-11/www/wwkb), research use |
| Chameleon, Squirrel (MUSAE) | [Rozemberczki et al. 2021](https://github.com/benedekrozemberczki/MUSAE), GPL-3.0 |
| Actor (film) | [Tang & Sun 2009](https://github.com/graphdml-uiuc-jlu/geom-gcn), research use |
| Heterophilous Graphs (filtered + new) | [Platonov et al. 2023](https://github.com/yandex-research/heterophilous-graphs), MIT License |
