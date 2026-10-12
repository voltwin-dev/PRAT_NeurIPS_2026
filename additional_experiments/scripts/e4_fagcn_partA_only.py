"""Homophily sweep with FAGCN only, for the signed-attention comparison.

FAGCN runs with no hyperparameter search, under the same fixed Table 9
configuration as PRAT and GAT, with the same data seed, split seeds and five
runs, so it drops into the existing figures without changing anything else.
The signature sweep and the PRAT and GAT controls were run separately and are
already saved; this file only produces the homophily curve.

FAGCN's residual weight is fixed to the eps used for the benchmark tables.
"""
import json
import os
import sys

sys.path.insert(0, "/home/sky/prat/PRAT_private")
os.chdir("/home/sky/prat/PRAT_private")

import experiments.synthetic_data.advanced_exp as A          # noqa: E402
from models.model import FAGCNModel                           # noqa: E402

OUT = "/home/sky/prat/results"
os.makedirs(OUT, exist_ok=True)


class FAGCNFixed(FAGCNModel):
    """FAGCN with the residual weight used for the benchmark tables."""

    def __init__(self, nfeat, nhid, nclass, nlayers, heads=4, drop_in=0.5,
                 drop=0.5):
        super().__init__(nfeat, nhid, nclass, nlayers, heads, drop_in, drop,
                         eps=0.0)


A.MODEL_CLASSES.update({"FAGCN": FAGCNFixed})
A.MODEL_NAMES = ["FAGCN"]
A.CONV_DISPLAY_NAMES.update({"FAGCN": "FAGCN"})

print(f"[e4_fagcnA] fixed config: {A.MODEL_CONFIG}", flush=True)
print(f"[e4_fagcnA] models: {A.MODEL_NAMES}", flush=True)

results, _, actual_h, _, sig_used = A.run_performance_experiment(verbose=True)

with open(f"{OUT}/e4_fagcn_partA.json", "w") as f:
    json.dump({"config": A.MODEL_CONFIG,
               "results": {m: {str(h): v for h, v in hv.items()}
                           for m, hv in results.items()},
               "actual_homophily": {str(k): float(v) for k, v in actual_h.items()},
               "signature_used": {str(k): list(v) for k, v in sig_used.items()}},
              f, indent=1)
print("[e4_fagcnA] ALL DONE", flush=True)
