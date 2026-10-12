"""Synthetic study with FAGCN added, for the signed-attention comparison.

FAGCN is the attention-style signed baseline the signed-attention question points to,
so it belongs in the figures that isolate the attention family. It is run with
no hyperparameter search, under the same fixed Table 9 configuration as PRAT
and GAT, with the same data seed, the same split seeds and the same five runs,
so the three curves differ only in the model. PRAT and GATConv are included as
controls, which also checks that this run reproduces the stored curves.

FAGCN's residual weight is fixed to the eps used for the benchmark tables.

Part A is the homophily sweep of Fig. 2, Part B the signature sweep of Fig. 5.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, "/home/sky/prat/PRAT_private")
os.chdir("/home/sky/prat/PRAT_private")

import experiments.synthetic_data.advanced_exp as A          # noqa: E402
from experiments.synthetic_data.data_generation import (      # noqa: E402
    generate_synthetic_heterophilic_dataset_with_signature, compute_homophily)
from models.model import FAGCNModel                           # noqa: E402
from utils.utils import (create_random_split, set_seed,       # noqa: E402
                         train_and_evaluate)

OUT = "/home/sky/prat/results"
os.makedirs(OUT, exist_ok=True)


class FAGCNFixed(FAGCNModel):
    """FAGCN with the residual weight used for the benchmark tables."""

    def __init__(self, nfeat, nhid, nclass, nlayers, heads=4, drop_in=0.5,
                 drop=0.5):
        super().__init__(nfeat, nhid, nclass, nlayers, heads, drop_in, drop,
                         eps=0.0)


A.MODEL_CLASSES.update({"FAGCN": FAGCNFixed})
A.MODEL_NAMES = ["PRAT", "GATConv", "FAGCN"]
A.CONV_DISPLAY_NAMES.update({"FAGCN": "FAGCN"})

CFG = A.MODEL_CONFIG
DATA_CONFIG = A.DATA_CONFIG
print(f"[e4_fagcn] fixed config: {CFG}", flush=True)

# ---------------- Part B: signature sweep at fixed homophily ----------------
print("=" * 70, flush=True)
print("[e4_fagcn] Part B: signatures at h_E=0.5", flush=True)
partB = {}
for sig in [(5, 0, 0), (4, 0, 1), (3, 0, 2)]:
    lbl = f"{sig[0]}p-{sig[2]}n"
    partB[lbl] = {m: [] for m in A.MODEL_NAMES}
    try:
        data, eigenvalues = generate_synthetic_heterophilic_dataset_with_signature(
            n=DATA_CONFIG["n"], m=DATA_CONFIG["m"],
            num_classes=DATA_CONFIG["num_classes"], m1=DATA_CONFIG["m1"],
            m2=DATA_CONFIG["m2"], num_edges=DATA_CONFIG["num_edges"],
            homophily_ratio=0.5, target_signature=sig,
            feature_noise_std=DATA_CONFIG["feature_noise_std"], seed=42)
    except Exception as exc:
        print(f"  {lbl}: generation failed ({exc})", flush=True)
        partB[lbl] = {"error": str(exc)}
        continue
    data = A.preprocess_edges(data)
    print(f"  {lbl}: h={compute_homophily(data):.3f}", flush=True)
    nfeat, nclass = data.x.size(1), data.num_classes
    for run in range(A.NUM_RUNS):
        tr, va, te = create_random_split(data.num_nodes, seed=42 + run)
        data.train_mask, data.val_mask, data.test_mask = tr, va, te
        for mname in A.MODEL_NAMES:
            set_seed(42)
            model = A.create_model(mname, nfeat, CFG["nhid"], nclass,
                                   CFG["nlayers"], CFG["heads"], CFG["drop_in"],
                                   CFG["drop"], init_type=CFG["init_type"],
                                   data=data)
            partB[lbl][mname].append(train_and_evaluate(model, data, CFG,
                                                        verbose=False))
    print("  " + lbl + ": " + str({m: f"{np.mean(v)*100:.2f}+/-{np.std(v)*100:.2f}"
                                   for m, v in partB[lbl].items() if v}), flush=True)
    with open(f"{OUT}/e4_fagcn_partB.json", "w") as f:
        json.dump({"config": CFG, "results": partB}, f, indent=1)
print("[e4_fagcn] Part B done", flush=True)

# ---------------- Part A: homophily sweep ----------------
print("=" * 70, flush=True)
print("[e4_fagcn] Part A: homophily sweep", flush=True)
results, _, actual_h, _, sig_used = A.run_performance_experiment(verbose=True)
with open(f"{OUT}/e4_fagcn_partA.json", "w") as f:
    json.dump({"config": CFG,
               "results": {m: {str(h): v for h, v in hv.items()}
                           for m, hv in results.items()},
               "actual_homophily": {str(k): float(v) for k, v in actual_h.items()},
               "signature_used": {str(k): list(v) for k, v in sig_used.items()}},
              f, indent=1)
print("[e4_fagcn] ALL DONE", flush=True)
