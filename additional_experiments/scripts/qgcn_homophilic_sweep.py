"""Q-GCN on the homophilic benchmarks over the standard-benchmark search space.

The embedding width stays at 64. Depth, the time dimension of Q_beta^{s,t},
both dropouts, the learning rate and the weight decay are searched over the
same ranges the standard-benchmark sweep uses, the configuration is chosen on
validation accuracy over three splits, and the chosen one is evaluated on all
ten. The configuration the earlier pass selected is enqueued as the first
trial. Training length and early stopping match the earlier Q-GCN runs so the
row stays internally comparable.
"""
import json
import os
import sys
import time

import numpy as np
import optuna
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/sky/prat/PRAT_private")
os.chdir("/home/sky/prat/PRAT_private/experiments/benchmark_data")
sys.path.insert(0, ".")

from models.qgcn import QGCN                                          # noqa: E402
from hyperparams_tuning import get_data                               # noqa: E402
from utils.utils import create_random_split, set_seed                 # noqa: E402

OUT = "/home/sky/prat/results"
DATASETS = ["cora", "citeseer", "pubmed"]
DIM = 64
EPOCHS = 500
PATIENCE = 100
VAL_SPLITS = 3
N_TRIALS = 14
TIMEOUT = 1700

SEED_CFG = {
    "cora": dict(nlayers=2, time_dim=48, drop_in=0.0, drop=0.0, lr=1e-2, weight_decay=1e-5),
    "citeseer": dict(nlayers=2, time_dim=48, drop_in=0.0, drop=0.0, lr=1e-2, weight_decay=1e-5),
    "pubmed": dict(nlayers=2, time_dim=16, drop_in=0.0, drop=0.0, lr=1e-2, weight_decay=1e-5),
}


def train_eval(data, cfg, nclass, device):
    """Same loop and early-stopping rule as the harness, but also returns the
    validation score so configurations can be selected on it."""
    set_seed(42)
    model = QGCN(nfeat=data.x.size(1), nhid=DIM, nclass=nclass,
                 nlayers=cfg["nlayers"], heads=1, drop_in=cfg["drop_in"],
                 drop=cfg["drop"], time_dim=cfg["time_dim"]).to(device)
    d = data.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"],
                           weight_decay=cfg["weight_decay"])
    best_val, best_test, waited = 0.0, 0.0, 0
    for _ in range(EPOCHS):
        model.train()
        opt.zero_grad()
        out = model(d)
        F.cross_entropy(out[d.train_mask], d.y[d.train_mask]).backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            pred = model(d).argmax(dim=1)
            v = (pred[d.val_mask] == d.y[d.val_mask]).float().mean().item()
            t = (pred[d.test_mask] == d.y[d.test_mask]).float().mean().item()
        if v > best_val:
            best_val, best_test, waited = v, t, 0
        else:
            waited += 1
            if waited >= PATIENCE:
                break
    return best_val, best_test


def over_splits(data, cfg, nclass, device, splits):
    vals, tests = [], []
    for s in splits:
        tr, va, te = create_random_split(data.num_nodes, seed=42 + s)
        data.train_mask, data.val_mask, data.test_mask = tr, va, te
        v, t = train_eval(data, cfg, nclass, device)
        vals.append(v)
        tests.append(t)
        torch.cuda.empty_cache()
    return float(np.mean(vals)), tests


def main():
    device = "cuda:0"
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    results = {}
    for name in DATASETS:
        data = get_data(name)
        nclass = int(data.y.max()) + 1

        def objective(trial, data=data, nclass=nclass):
            cfg = {
                "nlayers": trial.suggest_categorical("nlayers", [2, 3, 4]),
                "time_dim": trial.suggest_categorical("time_dim", [1, 3, 16, 48, 64]),
                "drop_in": trial.suggest_float("drop_in", 0.0, 0.9),
                "drop": trial.suggest_float("drop", 0.0, 0.9),
                "lr": trial.suggest_float("lr", 3e-5, 1e-1, log=True),
                "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True),
            }
            v, _ = over_splits(data, cfg, nclass, device, range(VAL_SPLITS))
            return v

        study = optuna.create_study(
            direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
        study.enqueue_trial(SEED_CFG[name])
        t0 = time.time()
        study.optimize(objective, n_trials=N_TRIALS, timeout=TIMEOUT)
        best = study.best_params

        _, accs = over_splits(data, best, nclass, device, range(10))
        results[name] = {"mean": float(np.mean(accs)),
                         "std": float(np.std(accs, ddof=1)), "values": accs,
                         "selected_config": best,
                         "val_acc": float(study.best_value),
                         "n_trials": len(study.trials),
                         "search_seconds": round(time.time() - t0)}
        print(f"[qgcn_sweep] {name:9s}: {np.mean(accs) * 100:.2f}"
              f"+/-{np.std(accs, ddof=1) * 100:.2f}  trials={len(study.trials)}  "
              f"cfg={best}", flush=True)
        with open(f"{OUT}/qgcn_homophilic_sweep.json", "w") as f:
            json.dump({"dim": DIM, "epochs": EPOCHS, "patience": PATIENCE,
                       "space": {"nlayers": [2, 3, 4],
                                 "time_dim": [1, 3, 16, 48, 64],
                                 "drop_in": [0.0, 0.9], "drop": [0.0, 0.9],
                                 "lr": [3e-5, 1e-1],
                                 "weight_decay": [1e-5, 1e-2]},
                       "splits": "random 60/20/20, seeds 42-51",
                       "results": results}, f, indent=1)
    print("[qgcn_sweep] ALL DONE", flush=True)


if __name__ == "__main__":
    main()
