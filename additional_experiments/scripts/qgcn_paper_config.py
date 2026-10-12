"""Q-GCN on our heterophilic benchmarks, using the authors' released settings.

Configuration follows the Q-GCN paper and repo rather than a search of our own:
embedding dimension s + t = 16 with the six time dimensions the paper reports
(t in {1, 2, 3, 14, 15, 16}, Sec. 4.2), 2 layers, lr 0.01, dropout 0.0,
weight decay 0.0, Adam (config.py defaults). Curvature beta is trainable and
initialized at -1, as in every released Q-GCN command (`--c None`).

Splits are the Pei et al. 60/20/20 splits used by our Table 3, and the
Platonov filtered splits for the filtered pair, so the numbers line up with
the tables they will be compared against.
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/sky/prat/PRAT_private")
os.chdir("/home/sky/prat/PRAT_private/experiments/benchmark_data")
sys.path.insert(0, ".")

from hyperparams_tuning import create_model, get_data       # noqa: E402
from utils.utils import set_seed, train_and_evaluate        # noqa: E402

OUT = "/home/sky/prat/results"
os.makedirs(OUT, exist_ok=True)

# authors' released defaults (config.py) + paper's NC embedding size
CFG = {"nhid": 16, "nlayers": 2, "heads": 1, "drop_in": 0.0, "drop": 0.0,
       "lr": 0.01, "weight_decay": 0.0, "epochs": 500, "patience": 100}
TIME_DIMS = [1, 2, 3, 14, 15, 16]           # the paper's six variants at s+t=16
DATASETS = ["cornell", "texas", "chameleon", "squirrel", "film",
            "chameleon-filtered", "squirrel-filtered"]


def main():
    results = {}
    for t in TIME_DIMS:
        model_name = f"QGCN_t{t}"
        results[model_name] = {}
        for ds in DATASETS:
            accs = []
            for split in range(10):
                data = get_data(ds, split=split)
                set_seed(42)
                model = create_model(model_name, data.x.size(1), CFG["nhid"],
                                     int(data.y.max()) + 1, CFG["nlayers"],
                                     CFG["heads"], CFG["drop_in"], CFG["drop"],
                                     data=data)
                accs.append(train_and_evaluate(model, data, CFG, verbose=False))
                torch.cuda.empty_cache()
            results[model_name][ds] = {
                "mean": float(np.mean(accs)), "std": float(np.std(accs, ddof=1)),
                "values": accs}
            print(f"[qgcn_paper] {model_name:9s} {ds:20s}: "
                  f"{np.mean(accs)*100:.2f}+/-{np.std(accs, ddof=1)*100:.2f}",
                  flush=True)
        with open(f"{OUT}/qgcn_paper_config.json", "w") as f:
            json.dump({"config": CFG, "time_dims": TIME_DIMS,
                       "results": results}, f, indent=1)
    # best signature per dataset, which is how the paper presents its variants
    print("\n=== best time dimension per dataset ===", flush=True)
    for ds in DATASETS:
        best = max(((m, r[ds]["mean"], r[ds]["std"]) for m, r in results.items()
                    if ds in r), key=lambda z: z[1])
        print(f"  {ds:20s}: {best[0]:9s} {best[1]*100:.2f}+/-{best[2]*100:.2f}",
              flush=True)
    print("[qgcn_paper] ALL DONE", flush=True)


if __name__ == "__main__":
    main()
