"""Finish the Q-GCN homophilic sweep on PubMed.

Same setup as the cora and citeseer studies. The difference is error handling:
the released pseudo-hyperboloid raises an assertion when its logarithmic map
produces a NaN, which some sampled configurations trigger on this graph. A
configuration that does that is scored as a failure and the search continues,
and the final ten-split evaluation walks the configurations in order of
validation score until one completes every split.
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
NAME = "pubmed"
DIM = 64
EPOCHS = 500
PATIENCE = 100
VAL_SPLITS = 3
N_TRIALS = 8
TIMEOUT = 1500
SEED_CFG = dict(nlayers=2, time_dim=16, drop_in=0.0, drop=0.0,
                lr=1e-2, weight_decay=1e-5)


def train_eval(data, cfg, nclass, device):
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
    data = get_data(NAME)
    nclass = int(data.y.max()) + 1

    def objective(trial):
        cfg = {
            "nlayers": trial.suggest_categorical("nlayers", [2, 3, 4]),
            "time_dim": trial.suggest_categorical("time_dim", [1, 3, 16, 48, 64]),
            "drop_in": trial.suggest_float("drop_in", 0.0, 0.9),
            "drop": trial.suggest_float("drop", 0.0, 0.9),
            "lr": trial.suggest_float("lr", 3e-5, 1e-1, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True),
        }
        try:
            v, _ = over_splits(data, cfg, nclass, device, range(VAL_SPLITS))
        except (AssertionError, RuntimeError, ValueError) as exc:
            print(f"[qgcn_pubmed] trial rejected ({type(exc).__name__}): {cfg}",
                  flush=True)
            torch.cuda.empty_cache()
            return 0.0
        return v

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=42))
    study.enqueue_trial(SEED_CFG)
    t0 = time.time()
    study.optimize(objective, n_trials=N_TRIALS, timeout=TIMEOUT)

    ranked = sorted((t for t in study.trials if t.value is not None),
                    key=lambda t: t.value, reverse=True)
    chosen, accs = None, None
    for t in ranked:
        try:
            _, a = over_splits(data, t.params, nclass, device, range(10))
        except (AssertionError, RuntimeError, ValueError) as exc:
            print(f"[qgcn_pubmed] final eval rejected "
                  f"({type(exc).__name__}): {t.params}", flush=True)
            torch.cuda.empty_cache()
            continue
        chosen, accs = t, a
        break
    if chosen is None:
        raise RuntimeError("no configuration completed all ten splits")

    path = f"{OUT}/qgcn_homophilic_sweep.json"
    blob = json.load(open(path))
    blob["results"][NAME] = {
        "mean": float(np.mean(accs)), "std": float(np.std(accs, ddof=1)),
        "values": accs, "selected_config": chosen.params,
        "val_acc": float(chosen.value), "n_trials": len(study.trials),
        "search_seconds": round(time.time() - t0)}
    with open(path, "w") as f:
        json.dump(blob, f, indent=1)
    print(f"[qgcn_pubmed] {NAME}: {np.mean(accs) * 100:.2f}"
          f"+/-{np.std(accs, ddof=1) * 100:.2f}  trials={len(study.trials)}  "
          f"cfg={chosen.params}", flush=True)
    print("[qgcn_pubmed] ALL DONE", flush=True)


if __name__ == "__main__":
    main()
