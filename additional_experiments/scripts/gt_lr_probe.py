"""Probe whether GT's low Cornell/Texas numbers are a learning-rate artifact."""
import os, sys
import numpy as np, torch
sys.path.insert(0, "/home/sky/prat/heterophilous-graphs")
os.chdir("/home/sky/prat/heterophilous-graphs")
sys.path.insert(0, "/home/sky/prat")
from official_gt_grid import Dataset, load_pei_splits, run_split
for ds_name in ["cornell", "texas"]:
    ds = Dataset(name=ds_name, add_self_loops=True, device="cuda:0")
    tr, va, te = load_pei_splits(ds_name, ds.graph.num_nodes(), "cuda:0")
    ds.train_idx_list, ds.val_idx_list, ds.test_idx_list = tr, va, te
    ds.num_data_splits = 10
    for lr in [3e-5, 1e-3, 1e-2]:
        for h, L in [(64, 2), (512, 2)]:
            accs, vals = [], []
            for s in range(5):
                ds.cur_data_split = s
                v, t = run_split(ds, "GT", {"hidden_dim": h, "num_layers": L, "lr": lr}, "cuda:0")
                vals.append(v); accs.append(t)
            print(f"{ds_name:8s} GT lr={lr:<7} h={h:<4} L={L}: val {np.mean(vals)*100:.2f} test {np.mean(accs)*100:.2f}", flush=True)
