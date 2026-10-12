"""GT and GT-sep on the three homophilic benchmarks.

Run exactly as on the heterophilic ones: the same released implementation,
selection on validation over three splits, then a ten-split evaluation on the
splits the standard-benchmark pipeline generates for these datasets. The width
is the 64 that every model in the standard-benchmark table uses, and depth and
learning rate are searched over the same grid as before.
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

from official_gt_grid import FIXED, VAL_SPLITS, Dataset, run_split  # noqa: E402

OUT = "/home/sky/prat/results"
DATASETS = ["cora", "citeseer", "pubmed"]
GRID = [dict(zip(("hidden_dim", "num_layers", "lr"), v))
        for v in itertools.product([64], [2, 5], [3e-5, 1e-3, 1e-2])]


def main():
    device = "cuda:0"
    out = {}
    for model in ["GT", "GT-sep"]:
        out[model] = {}
        for name in DATASETS:
            ds = Dataset(name=name, add_self_loops=True, device=device)
            best_cfg, best_v = None, -float("inf")
            for cfg in GRID:
                vals = []
                for s in range(VAL_SPLITS):
                    ds.cur_data_split = s
                    v, _ = run_split(ds, model, cfg, device)
                    vals.append(v)
                    torch.cuda.empty_cache()
                m = float(np.mean(vals))
                if m > best_v:
                    best_v, best_cfg = m, cfg
            accs = []
            for s in range(10):
                ds.cur_data_split = s
                _, t = run_split(ds, model, best_cfg, device)
                accs.append(t)
                torch.cuda.empty_cache()
            out[model][name] = {
                "mean": float(np.mean(accs)), "std": float(np.std(accs, ddof=1)),
                "values": accs, "selected_config": best_cfg, "val_acc": best_v}
            print(f"[gt_homo] {model:7s} {name:9s}: {np.mean(accs) * 100:.2f}"
                  f"+/-{np.std(accs, ddof=1) * 100:.2f}  cfg={best_cfg}",
                  flush=True)
            with open(f"{OUT}/gt_homophilic.json", "w") as f:
                json.dump({"grid": {"hidden_dim": [64], "num_layers": [2, 5],
                                    "lr": [3e-5, 1e-3, 1e-2]}, "fixed": FIXED,
                           "splits": "random 60/20/20, seeds 42-51",
                           "results": out}, f, indent=1)
    print("[gt_homo] ALL DONE", flush=True)


if __name__ == "__main__":
    main()
