"""Q-GCN on the three homophilic benchmarks.

Same setup as the heterophilic run: the same embedding width, the same swept
time dimension of Q_beta^{s,t}, selection on three splits and a ten-split
evaluation, on the splits the standard-benchmark pipeline generates for these
datasets.
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/sky/prat/PRAT_private")
os.chdir("/home/sky/prat/PRAT_private/experiments/benchmark_data")
sys.path.insert(0, ".")

from models.qgcn import QGCN                                          # noqa: E402
from hyperparams_tuning import get_data                               # noqa: E402
from utils.utils import (create_random_split, set_seed,               # noqa: E402
                         train_and_evaluate)

OUT = "/home/sky/prat/results"
DIM = 64
TIME_DIMS = [1, 3, 16, 48, 64]
DROPOUT = 0.0
BASE = {"nlayers": 2, "lr": 0.01, "weight_decay": 0.0,
        "epochs": 500, "patience": 100}
VAL_SPLITS = 3
DATASETS = ["cora", "citeseer", "pubmed"]


def evaluate(data, t, nclass, splits):
    accs = []
    for s in splits:
        tr, va, te = create_random_split(data.num_nodes, seed=42 + s)
        data.train_mask, data.val_mask, data.test_mask = tr, va, te
        set_seed(42)
        model = QGCN(nfeat=data.x.size(1), nhid=DIM, nclass=nclass,
                     nlayers=BASE["nlayers"], heads=1, drop_in=DROPOUT,
                     drop=DROPOUT, time_dim=t)
        cfg = {"lr": BASE["lr"], "weight_decay": BASE["weight_decay"],
               "epochs": BASE["epochs"], "patience": BASE["patience"]}
        accs.append(train_and_evaluate(model, data, cfg, verbose=False))
        torch.cuda.empty_cache()
    return accs


def main():
    results = {}
    for ds in DATASETS:
        data = get_data(ds)
        nclass = int(data.y.max()) + 1
        best, best_val = None, -float("inf")
        for t in TIME_DIMS:
            m = float(np.mean(evaluate(data, t, nclass, range(VAL_SPLITS))))
            if m > best_val:
                best_val, best = m, t
        accs = evaluate(data, best, nclass, range(10))
        results[ds] = {"mean": float(np.mean(accs)),
                       "std": float(np.std(accs, ddof=1)), "values": accs,
                       "selected": {"dim": DIM, "time_dim": best,
                                    "dropout": DROPOUT},
                       "selection_score": best_val}
        print(f"[qgcn_homo] {ds:10s}: {np.mean(accs) * 100:.2f}"
              f"+/-{np.std(accs, ddof=1) * 100:.2f}  dim={DIM} t={best}",
              flush=True)
        with open(f"{OUT}/qgcn_homophilic.json", "w") as f:
            json.dump({"dim": DIM, "time_dims": TIME_DIMS, "dropout": DROPOUT,
                       "base": BASE, "splits": "random 60/20/20, seeds 42-51",
                       "results": results}, f, indent=1)
    print("[qgcn_homo] ALL DONE", flush=True)


if __name__ == "__main__":
    main()
