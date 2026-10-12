"""GT / GT-sep from the OFFICIAL Platonov et al. (2023) implementation, run on
the standard heterophilic benchmarks under the Pei et al. 60/20/20 splits used
in our Table 3.

Nothing is reimplemented: the model, training loop, scheduler and metrics come
from the released heterophilous-graphs code. The two adaptations are
(i) the node splits are replaced by the Pei splits our Table 3 uses, so the
numbers are comparable to that table, and (ii) hyperparameters are the
authors' released defaults (train.py argparse: 5 layers, hidden 512,
hidden_dim_multiplier 1, 8 heads, LayerNorm, dropout 0.2, lr 3e-5,
weight_decay 0, 1000 steps), i.e. no per-dataset search.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/sky/prat/heterophilous-graphs")
os.chdir("/home/sky/prat/heterophilous-graphs")

from datasets import Dataset                                   # noqa: E402
from model import Model                                        # noqa: E402
from utils import get_lr_scheduler_with_warmup, get_parameter_groups  # noqa: E402

PEI_ROOT = "/home/sky/prat/PRAT_private/experiments/benchmark_data/data"
OUT = "/home/sky/prat/results"

# authors' released defaults
CFG = {"num_layers": 5, "hidden_dim": 512, "hidden_dim_multiplier": 1,
       "num_heads": 8, "normalization": "LayerNorm", "dropout": 0.2,
       "lr": 3e-5, "weight_decay": 0.0, "num_steps": 1000,
       "warmup_proportion": 0.0}

# dataset name in the official npz  ->  (Pei split file pattern)
PEI_PATH = {
    "cornell": f"{PEI_ROOT}/cornell/cornell/raw/cornell_split_0.6_0.2_{{}}.npz",
    "texas":   f"{PEI_ROOT}/texas/texas/raw/texas_split_0.6_0.2_{{}}.npz",
    "chameleon": f"{PEI_ROOT}/chameleon/chameleon/geom_gcn/raw/chameleon_split_0.6_0.2_{{}}.npz",
    "squirrel":  f"{PEI_ROOT}/squirrel/squirrel/geom_gcn/raw/squirrel_split_0.6_0.2_{{}}.npz",
    "actor":     f"{PEI_ROOT}/film/raw/film_split_0.6_0.2_{{}}.npz",
}


def load_pei_splits(name, num_nodes, device):
    tr, va, te = [], [], []
    for i in range(10):
        p = PEI_PATH[name].format(i)
        if not os.path.exists(p):
            raise FileNotFoundError(p)
        d = np.load(p)
        tr.append(torch.where(torch.tensor(d["train_mask"], dtype=torch.bool))[0].to(device))
        va.append(torch.where(torch.tensor(d["val_mask"], dtype=torch.bool))[0].to(device))
        te.append(torch.where(torch.tensor(d["test_mask"], dtype=torch.bool))[0].to(device))
        assert len(d["train_mask"]) == num_nodes, (len(d["train_mask"]), num_nodes)
    return tr, va, te


def run_split(ds, model_name, device):
    torch.manual_seed(42)
    model = Model(model_name=model_name, num_layers=CFG["num_layers"],
                  input_dim=ds.num_node_features, hidden_dim=CFG["hidden_dim"],
                  output_dim=ds.num_targets,
                  hidden_dim_multiplier=CFG["hidden_dim_multiplier"],
                  num_heads=CFG["num_heads"], normalization=CFG["normalization"],
                  dropout=CFG["dropout"]).to(device)
    opt = torch.optim.AdamW(get_parameter_groups(model), lr=CFG["lr"],
                            weight_decay=CFG["weight_decay"])
    sched = get_lr_scheduler_with_warmup(optimizer=opt, num_warmup_steps=None,
                                         num_steps=CFG["num_steps"],
                                         warmup_proportion=CFG["warmup_proportion"])
    best_val, best_test = -float("inf"), -float("inf")
    for step in range(1, CFG["num_steps"] + 1):
        model.train()
        logits = model(graph=ds.graph, x=ds.node_features)
        loss = ds.loss_fn(input=logits[ds.train_idx], target=ds.labels[ds.train_idx])
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        sched.step()
        if step % 10 == 0 or step == CFG["num_steps"]:
            model.eval()
            with torch.no_grad():
                lg = model(graph=ds.graph, x=ds.node_features)
            pred = lg.argmax(axis=1)
            v = (pred[ds.val_idx] == ds.labels[ds.val_idx]).float().mean().item()
            t = (pred[ds.test_idx] == ds.labels[ds.test_idx]).float().mean().item()
            if v > best_val:
                best_val, best_test = v, t
    return best_test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["GT", "GT-sep"])
    ap.add_argument("--datasets", nargs="+",
                    default=["cornell", "texas", "chameleon", "squirrel", "actor"])
    args = ap.parse_args()
    device = "cuda:0"
    results = {}
    for model_name in args.models:
        results[model_name] = {}
        for name in args.datasets:
            ds = Dataset(name=name, add_self_loops=True, device=device)
            tr, va, te = load_pei_splits(name, ds.graph.num_nodes(), device)
            ds.train_idx_list, ds.val_idx_list, ds.test_idx_list = tr, va, te
            ds.num_data_splits = 10
            accs = []
            for s in range(10):
                ds.cur_data_split = s
                accs.append(run_split(ds, model_name, device))
                torch.cuda.empty_cache()
            results[model_name][name] = {
                "mean": float(np.mean(accs)), "std": float(np.std(accs, ddof=1)),
                "values": accs}
            print(f"[official_gt] {model_name:7s} {name:10s}: "
                  f"{np.mean(accs)*100:.2f}+/-{np.std(accs, ddof=1)*100:.2f}", flush=True)
    with open(f"{OUT}/official_gt_pei.json", "w") as f:
        json.dump({"config": CFG, "splits": "Pei 60/20/20", "results": results}, f, indent=1)
    print("[official_gt] ALL DONE", flush=True)


if __name__ == "__main__":
    main()
