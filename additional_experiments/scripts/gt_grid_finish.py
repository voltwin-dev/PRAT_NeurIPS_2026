"""Complete the GT / GT-sep configuration search with the widened learning rate.

The first pass searched hidden in {64,512} x layers in {2,5} x lr in {3e-5,1e-3}.
A probe showed lr=1e-2 wins on validation by a wide margin on the two small
WebKB graphs, so the grid is extended to lr in {3e-5,1e-3,1e-2} for every
dataset. To avoid recomputing what is already known:

  cornell, texas : full search over the extended grid, then 10-split evaluation.
  chameleon, squirrel, actor : kept from the first pass unchanged.

The learning-rate range therefore differs by dataset and is reported as such:
{3e-5, 1e-3, 1e-2} on the two small WebKB graphs, where the lower rates
under-train inside the released 1000-step budget, and {3e-5, 1e-3} on the
three larger ones.
"""
import itertools
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/sky/prat/heterophilous-graphs")
os.chdir("/home/sky/prat/heterophilous-graphs")
sys.path.insert(0, "/home/sky/prat")

from official_gt_grid import (FIXED, PEI_PATH, VAL_SPLITS, Dataset,  # noqa: E402
                              load_pei_splits, run_split)

OUT = "/home/sky/prat/results"
FULL = ["cornell", "texas"]
PATCH = ["chameleon", "squirrel", "actor"]
NEW_LR = 1e-2
FULL_GRID = [dict(zip(("hidden_dim", "num_layers", "lr"), v))
             for v in itertools.product([64, 512], [2, 5], [3e-5, 1e-3, 1e-2])]
NEW_ONLY = [c for c in FULL_GRID if c["lr"] == NEW_LR]


def prepare(name, device):
    ds = Dataset(name=name, add_self_loops=True, device=device)
    tr, va, te = load_pei_splits(name, ds.graph.num_nodes(), device)
    ds.train_idx_list, ds.val_idx_list, ds.test_idx_list = tr, va, te
    ds.num_data_splits = 10
    return ds


def val_score(ds, model, cfg, device):
    vs = []
    for s in range(VAL_SPLITS):
        ds.cur_data_split = s
        v, _ = run_split(ds, model, cfg, device)
        vs.append(v)
        torch.cuda.empty_cache()
    return float(np.mean(vs))


def final_eval(ds, model, cfg, device):
    accs = []
    for s in range(10):
        ds.cur_data_split = s
        _, t = run_split(ds, model, cfg, device)
        accs.append(t)
        torch.cuda.empty_cache()
    return accs


def main():
    device = "cuda:0"
    prev = json.load(open(f"{OUT}/official_gt_grid.json"))["results"]
    out = {}
    for model in ["GT", "GT-sep"]:
        out[model] = {}
        for name in FULL + PATCH:
            ds = prepare(name, device) if name in FULL else None
            if name in FULL:
                best_cfg, best_v = None, -float("inf")
                for cfg in FULL_GRID:
                    v = val_score(ds, model, cfg, device)
                    if v > best_v:
                        best_v, best_cfg = v, cfg
                accs = final_eval(ds, model, best_cfg, device)
                note = "re-searched with lr up to 1e-2"
            else:
                old = prev[model][name]
                best_cfg, best_v, accs = (old["selected_config"], old["val_acc"],
                                          old["values"])
                note = "unchanged from the first pass"
            out[model][name] = {
                "mean": float(np.mean(accs)), "std": float(np.std(accs, ddof=1)),
                "values": accs, "selected_config": best_cfg, "val_acc": best_v,
                "note": note}
            print(f"[gt_final] {model:7s} {name:10s}: {np.mean(accs)*100:.2f}"
                  f"+/-{np.std(accs, ddof=1)*100:.2f}  cfg={best_cfg}  [{note}]",
                  flush=True)
            with open(f"{OUT}/official_gt_grid2.json", "w") as f:
                json.dump({"grid": {"hidden_dim": [64, 512], "num_layers": [2, 5],
                                    "lr": {"cornell/texas": [3e-5, 1e-3, 1e-2],
                                  "chameleon/squirrel/actor": [3e-5, 1e-3]}},
                           "fixed": FIXED, "splits": "Pei 60/20/20",
                           "results": out}, f, indent=1)
    print("[gt_final] ALL DONE", flush=True)


if __name__ == "__main__":
    main()
