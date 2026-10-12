"""Diagnostic for the Q-GCN Cornell / Texas numbers.

The additional experiments reports Q-GCN 44.32 on Cornell and 58.38 on Texas, which coincide
to two decimals with the GCN row of the submitted Table 3. WebKB test sets hold
37 nodes, so a 10-split mean is a multiple of 1/370 and collisions are possible,
but a collision is also what a degenerate (majority-class) predictor would give.
This script settles it by reporting, per split:
  - the majority-class baseline accuracy (predict the most frequent train label)
  - Q-GCN's accuracy with the selected configuration
  - how many distinct classes Q-GCN actually predicts on the test set
"""
import json
import os
import sys
from collections import Counter

import numpy as np
import torch

sys.path.insert(0, "/home/sky/prat/PRAT_private")
os.chdir("/home/sky/prat/PRAT_private/experiments/benchmark_data")
sys.path.insert(0, ".")

from models.qgcn import QGCN                                  # noqa: E402
from hyperparams_tuning import get_data                       # noqa: E402
from utils.utils import set_seed, train_and_evaluate          # noqa: E402

OUT = "/home/sky/prat/results"
# time dimension selected on validation in exp_results/qgcn_hpo.json
SELECTED = {"cornell": 1, "texas": 16}
BASE = {"nlayers": 2, "lr": 0.01, "weight_decay": 0.0, "epochs": 500, "patience": 100}

report = {}
for ds, t in SELECTED.items():
    data_list = [get_data(ds, split=s) for s in range(10)]
    nclass = int(data_list[0].y.max().item()) + 1
    rows = []
    for s, data in enumerate(data_list):
        y = data.y.cpu().numpy()
        train_mask = data.train_mask.cpu().numpy()
        test_mask = data.test_mask.cpu().numpy()
        majority = Counter(y[train_mask]).most_common(1)[0][0]
        majority_acc = float((y[test_mask] == majority).mean())

        set_seed(42)
        model = QGCN(nfeat=data.x.size(1), nhid=64, nclass=nclass,
                     nlayers=BASE["nlayers"], heads=1, drop_in=0.0, drop=0.0,
                     time_dim=t)
        cfg = {"lr": BASE["lr"], "weight_decay": BASE["weight_decay"],
               "epochs": BASE["epochs"], "patience": BASE["patience"]}
        # return_model restores the best-validation state, so the predictions
        # below are the ones behind the reported accuracy
        acc, best_model = train_and_evaluate(model, data, cfg, return_model=True)

        device = next(best_model.parameters()).device
        best_model.eval()
        with torch.no_grad():
            out = best_model(data.to(device))
            pred = out.argmax(dim=1).cpu().numpy()
        pred_test = pred[test_mask]
        rows.append({
            "split": s,
            "test_nodes": int(test_mask.sum()),
            "majority_class": int(majority),
            "majority_acc": round(majority_acc, 4),
            "qgcn_acc": round(float(acc), 4),
            "qgcn_distinct_pred_classes": int(len(set(pred_test.tolist()))),
            "qgcn_pred_histogram": {int(k): int(v) for k, v in Counter(pred_test.tolist()).items()},
        })
        print(ds, rows[-1], flush=True)

    report[ds] = {
        "time_dim": t,
        "num_classes": nclass,
        "majority_mean": round(float(np.mean([r["majority_acc"] for r in rows])) * 100, 2),
        "qgcn_mean": round(float(np.mean([r["qgcn_acc"] for r in rows])) * 100, 2),
        "qgcn_std": round(float(np.std([r["qgcn_acc"] for r in rows])) * 100, 2),
        "splits_where_qgcn_predicts_one_class": sum(
            1 for r in rows if r["qgcn_distinct_pred_classes"] == 1),
        "per_split": rows,
    }
    print(ds, {k: v for k, v in report[ds].items() if k != "per_split"}, flush=True)

with open(f"{OUT}/qgcn_cornell_texas_diag.json", "w") as f:
    json.dump(report, f, indent=1)
print("QGCN DIAG DONE")
