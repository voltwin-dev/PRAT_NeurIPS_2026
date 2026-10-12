"""Q-GCN on Cornell and Texas with an optimizer search, not only the time
dimension.

The reported Q-GCN row used the released defaults with the time dimension
selected on validation. The other baselines we added received a full search, so
this closes that asymmetry on the two WebKB graphs: time dimension, learning
rate, dropout and weight decay are all selected on validation over three
splits, and the selected configuration is evaluated on all ten.
"""
import json
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, "/home/sky/prat/PRAT_private")
os.chdir("/home/sky/prat/PRAT_private/experiments/benchmark_data")
sys.path.insert(0, ".")

from models.qgcn import QGCN                                  # noqa: E402
from hyperparams_tuning import get_data                       # noqa: E402
from utils.utils import set_seed, train_and_evaluate          # noqa: E402

OUT = "/home/sky/prat/results"
DATASETS = ["cornell", "texas"]
TIME_DIMS = [1, 3, 16, 48]
LRS = [0.01, 0.005, 0.001]
DROPOUTS = [0.0, 0.5]
WDS = [0.0, 5e-4]
NLAYERS = 2
EPOCHS, PATIENCE, DIM = 500, 100, 64
VAL_SPLITS = [0, 1, 2]
EVAL_SPLITS = list(range(10))


def run(data, t, lr, drop, wd, nclass):
    set_seed(42)
    model = QGCN(nfeat=data.x.size(1), nhid=DIM, nclass=nclass,
                 nlayers=NLAYERS, heads=1, drop_in=drop, drop=drop, time_dim=t)
    cfg = {"lr": lr, "weight_decay": wd, "epochs": EPOCHS, "patience": PATIENCE}
    return train_and_evaluate(model, data, cfg)


report = {"grid": {"time_dim": TIME_DIMS, "lr": LRS, "dropout": DROPOUTS,
                   "weight_decay": WDS, "nlayers": NLAYERS, "dim": DIM},
          "results": {}}

for ds in DATASETS:
    data_list = [get_data(ds, split=s) for s in range(10)]
    nclass = int(data_list[0].y.max().item()) + 1
    best, best_score = None, -1.0
    for t, lr, drop, wd in itertools.product(TIME_DIMS, LRS, DROPOUTS, WDS):
        scores = [run(data_list[s], t, lr, drop, wd, nclass) for s in VAL_SPLITS]
        score = float(np.mean(scores))
        print(f"  {ds} t={t} lr={lr} drop={drop} wd={wd}: {score*100:.2f}", flush=True)
        if score > best_score:
            best_score, best = score, dict(time_dim=t, lr=lr, dropout=drop, weight_decay=wd)
    accs = [run(data_list[s], best["time_dim"], best["lr"], best["dropout"],
                best["weight_decay"], nclass) for s in EVAL_SPLITS]
    report["results"][ds] = {
        "selected": best,
        "selection_score": round(best_score, 4),
        "mean": round(float(np.mean(accs)) * 100, 2),
        "std": round(float(np.std(accs)) * 100, 2),
        "values": [round(float(a), 4) for a in accs],
    }
    print(ds, report["results"][ds]["selected"], report["results"][ds]["mean"],
          "+/-", report["results"][ds]["std"], flush=True)

with open(f"{OUT}/qgcn_webkb_tuned.json", "w") as f:
    json.dump(report, f, indent=1)
print("QGCN WEBKB TUNE DONE")
