"""GT / GT-sep on the standard benchmarks using the authors' released default
configuration (no per-dataset search).

Configuration transcribed from the official Platonov et al. (2023) trainer
(heterophilous-graphs/train.py argparse defaults): num_layers 5,
hidden_dim 512, hidden_dim_multiplier 1, num_heads 8, LayerNorm,
dropout 0.2, lr 3e-5, weight_decay 0, num_steps 1000.

This is the "ported official implementation, authors' default configuration"
setting, reported separately from any per-dataset tuned numbers.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, "/home/sky/prat/PRAT_private")
os.chdir("/home/sky/prat/PRAT_private/experiments/benchmark_data")
sys.path.insert(0, ".")

from hyperparams_tuning import create_model, get_data  # noqa: E402
from utils.utils import create_random_split, set_seed, train_and_evaluate  # noqa: E402

OUT = "/home/sky/prat/results"
os.makedirs(OUT, exist_ok=True)

# Official Platonov defaults (train.py)
CFG = {"nhid": 512, "nlayers": 5, "heads": 8, "drop_in": 0.2, "drop": 0.2,
       "lr": 3e-5, "weight_decay": 0.0, "epochs": 1000, "patience": 100}

DATASETS = ["cornell", "texas", "chameleon", "squirrel", "film",
            "cora", "citeseer", "pubmed"]
MODELS = ["GT", "GTsep"]
HOMO = {"cora", "citeseer", "pubmed"}


def main():
    results = {}
    for model_name in MODELS:
        results[model_name] = {}
        for ds in DATASETS:
            accs = []
            for split in range(10):
                data = get_data(ds, split=split)
                if ds in HOMO:  # random 60/20/20 splits, as in the paper
                    tr, va, te = create_random_split(data.num_nodes, seed=42 + split)
                    data.train_mask, data.val_mask, data.test_mask = tr, va, te
                set_seed(42)
                model = create_model(model_name, data.x.size(1), CFG["nhid"],
                                     int(data.y.max()) + 1, CFG["nlayers"],
                                     CFG["heads"], CFG["drop_in"], CFG["drop"],
                                     data=data)
                accs.append(train_and_evaluate(model, data, CFG, verbose=False))
            results[model_name][ds] = {
                "mean": float(np.mean(accs)), "std": float(np.std(accs, ddof=1)),
                "values": accs}
            print(f"[gt_official] {model_name:6s} {ds:10s}: "
                  f"{np.mean(accs)*100:.2f}+/-{np.std(accs, ddof=1)*100:.2f}",
                  flush=True)
    with open(f"{OUT}/gt_official_config.json", "w") as f:
        json.dump({"config": CFG, "results": results}, f, indent=1)
    print("[gt_official] ALL DONE", flush=True)


if __name__ == "__main__":
    main()
