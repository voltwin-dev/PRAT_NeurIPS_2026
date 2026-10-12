"""GT and GT-sep on the homophilic benchmarks over the standard-benchmark
search space.

Width stays at the 64 that every model in that table uses. Depth, number of
heads, dropout, learning rate and weight decay are searched over the same
ranges the standard-benchmark sweep uses, the configuration is chosen on
validation accuracy over three splits, and the chosen one is evaluated on all
ten. The configuration the earlier pass selected is enqueued as the first trial
so the search starts from it.
"""
import json
import os
import sys
import time

import numpy as np
import optuna
import torch

sys.path.insert(0, "/home/sky/prat/heterophilous-graphs")
os.chdir("/home/sky/prat/heterophilous-graphs")

from datasets import Dataset                                          # noqa: E402
from model import Model                                               # noqa: E402
from utils import (get_lr_scheduler_with_warmup,                      # noqa: E402
                   get_parameter_groups)

OUT = "/home/sky/prat/results"
DATASETS = ["cora", "citeseer", "pubmed"]
HIDDEN = 64
NUM_STEPS = 1000
VAL_SPLITS = 3
N_TRIALS = 20
TIMEOUT = 1020

# Previously selected configurations, used to seed each search.
SEED_CFG = {
    ("GT", "cora"): dict(num_layers=5, num_heads=8, dropout=0.2, lr=3e-5, weight_decay=1e-5),
    ("GT", "citeseer"): dict(num_layers=2, num_heads=8, dropout=0.2, lr=1e-3, weight_decay=1e-5),
    ("GT", "pubmed"): dict(num_layers=5, num_heads=8, dropout=0.2, lr=1e-2, weight_decay=1e-5),
    ("GT-sep", "cora"): dict(num_layers=5, num_heads=8, dropout=0.2, lr=3e-5, weight_decay=1e-5),
    ("GT-sep", "citeseer"): dict(num_layers=2, num_heads=8, dropout=0.2, lr=1e-3, weight_decay=1e-5),
    ("GT-sep", "pubmed"): dict(num_layers=5, num_heads=8, dropout=0.2, lr=1e-3, weight_decay=1e-5),
}


def run_split(ds, model_name, cfg, device):
    torch.manual_seed(42)
    model = Model(model_name=model_name, num_layers=cfg["num_layers"],
                  input_dim=ds.num_node_features, hidden_dim=HIDDEN,
                  output_dim=ds.num_targets, hidden_dim_multiplier=1,
                  num_heads=cfg["num_heads"], normalization="LayerNorm",
                  dropout=cfg["dropout"]).to(device)
    opt = torch.optim.AdamW(get_parameter_groups(model), lr=cfg["lr"],
                            weight_decay=cfg["weight_decay"])
    sched = get_lr_scheduler_with_warmup(optimizer=opt, num_warmup_steps=None,
                                         num_steps=NUM_STEPS,
                                         warmup_proportion=0.0)
    best_val, best_test = -float("inf"), -float("inf")
    for step in range(1, NUM_STEPS + 1):
        model.train()
        logits = model(graph=ds.graph, x=ds.node_features)
        ds.loss_fn(input=logits[ds.train_idx],
                   target=ds.labels[ds.train_idx]).backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        sched.step()
        if step % 10 == 0 or step == NUM_STEPS:
            model.eval()
            with torch.no_grad():
                lg = model(graph=ds.graph, x=ds.node_features)
            pred = lg.argmax(axis=1)
            v = (pred[ds.val_idx] == ds.labels[ds.val_idx]).float().mean().item()
            t = (pred[ds.test_idx] == ds.labels[ds.test_idx]).float().mean().item()
            if v > best_val:
                best_val, best_test = v, t
    return best_val, best_test


def val_score(ds, model_name, cfg, device):
    vals = []
    for s in range(VAL_SPLITS):
        ds.cur_data_split = s
        v, _ = run_split(ds, model_name, cfg, device)
        vals.append(v)
        torch.cuda.empty_cache()
    return float(np.mean(vals))


def main():
    device = "cuda:0"
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    out = {}
    for model_name in ["GT", "GT-sep"]:
        out[model_name] = {}
        for name in DATASETS:
            ds = Dataset(name=name, add_self_loops=True, device=device)

            def objective(trial, ds=ds, model_name=model_name):
                cfg = {
                    "num_layers": trial.suggest_categorical("num_layers", [1, 2, 3, 4, 5]),
                    "num_heads": trial.suggest_categorical("num_heads", [1, 2, 4, 8, 16]),
                    "dropout": trial.suggest_float("dropout", 0.0, 0.9),
                    "lr": trial.suggest_float("lr", 3e-5, 1e-1, log=True),
                    "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True),
                }
                return val_score(ds, model_name, cfg, device)

            study = optuna.create_study(
                direction="maximize",
                sampler=optuna.samplers.TPESampler(seed=42))
            study.enqueue_trial(SEED_CFG[(model_name, name)])
            t0 = time.time()
            study.optimize(objective, n_trials=N_TRIALS, timeout=TIMEOUT)
            best = study.best_params

            accs = []
            for s in range(10):
                ds.cur_data_split = s
                _, t = run_split(ds, model_name, best, device)
                accs.append(t)
                torch.cuda.empty_cache()

            out[model_name][name] = {
                "mean": float(np.mean(accs)), "std": float(np.std(accs, ddof=1)),
                "values": accs, "selected_config": best,
                "val_acc": float(study.best_value),
                "n_trials": len(study.trials),
                "search_seconds": round(time.time() - t0)}
            print(f"[gt_sweep] {model_name:7s} {name:9s}: "
                  f"{np.mean(accs) * 100:.2f}+/-{np.std(accs, ddof=1) * 100:.2f}  "
                  f"trials={len(study.trials)}  cfg={best}", flush=True)
            with open(f"{OUT}/gt_homophilic_sweep.json", "w") as f:
                json.dump({"hidden_dim": HIDDEN, "num_steps": NUM_STEPS,
                           "space": {"num_layers": [1, 2, 3, 4, 5],
                                     "num_heads": [1, 2, 4, 8, 16],
                                     "dropout": [0.0, 0.9],
                                     "lr": [3e-5, 1e-1],
                                     "weight_decay": [1e-5, 1e-2]},
                           "splits": "random 60/20/20, seeds 42-51",
                           "results": out}, f, indent=1)
    print("[gt_sweep] ALL DONE", flush=True)


if __name__ == "__main__":
    main()
