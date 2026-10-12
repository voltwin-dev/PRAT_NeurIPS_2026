"""E4: synthetic experiments (paper Figs. 2 and 5) with stronger baselines.

Extends the paper's synthetic pipelines with GPR-GNN, BernNet, and H2GCN
(signed-attention comparison), keeping the exact Table 9 protocol: fixed shared
hyperparameters, data seed 42, split seeds 42+run, train seed 42, 5 runs.

Part A (Fig. 2 analog): homophily sweep 0.0..1.0 step 0.05, adaptive
signature per level, via advanced_exp.run_performance_experiment with an
extended model registry.
Part B (Fig. 5 analog): fixed h_E=0.5, signatures (5,0,0)/(4,0,1)/(3,0,2),
replicated here because signature_exp hardcodes its model list.
Outputs JSON to /home/sky/prat/results/.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, "/home/sky/prat/PRAT_private")
os.chdir("/home/sky/prat/PRAT_private")

import experiments.synthetic_data.advanced_exp as A  # noqa: E402
from experiments.synthetic_data.data_generation import (  # noqa: E402
    generate_synthetic_heterophilic_dataset_with_signature, compute_homophily)
from models.model import (  # noqa: E402
    GPRGNNModel, BernNetModel, H2GCNModel)
from utils.utils import (  # noqa: E402
    create_random_split, set_seed, train_and_evaluate)

OUT = "/home/sky/prat/results"
os.makedirs(OUT, exist_ok=True)

# ---- extend the Fig.2 pipeline registry ----
A.MODEL_CLASSES.update({"GPRGNN": GPRGNNModel, "BernNet": BernNetModel,
                        "H2GCN": H2GCNModel})
A.MODEL_NAMES = ["PRAT", "GATConv", "GATv2Conv", "GPRGNN", "BernNet", "H2GCN"]
A.CONV_DISPLAY_NAMES.update({"GPRGNN": "GPR-GNN", "BernNet": "BernNet",
                             "H2GCN": "H2GCN"})

# ================= Part B first (fast): Fig.5 analog =================
SKIP_B = os.path.exists(f"{OUT}/e4_partB_signature_sweep.json")
print("=" * 80)
print("E4 Part B: signature sweep at fixed h_E=0.5, 6 models x 5 runs"
      + (" [SKIP: already saved]" if SKIP_B else ""))
print("=" * 80, flush=True)

DATA_CONFIG = A.DATA_CONFIG
CFG = A.MODEL_CONFIG
SIGS = [] if SKIP_B else [(5, 0, 0), (4, 0, 1), (3, 0, 2)]
partB = {}
for sig in SIGS:
    lbl = f"{sig[0]}p-{sig[2]}n"
    partB[lbl] = {m: [] for m in A.MODEL_NAMES}
    try:
        data, eigenvalues = generate_synthetic_heterophilic_dataset_with_signature(
            n=DATA_CONFIG["n"], m=DATA_CONFIG["m"],
            num_classes=DATA_CONFIG["num_classes"], m1=DATA_CONFIG["m1"],
            m2=DATA_CONFIG["m2"], num_edges=DATA_CONFIG["num_edges"],
            homophily_ratio=0.5, target_signature=sig,
            feature_noise_std=DATA_CONFIG["feature_noise_std"], seed=42)
    except Exception as e:
        print(f"  {lbl}: generation FAILED ({e})", flush=True)
        partB[lbl]["error"] = str(e)
        continue
    data = A.preprocess_edges(data)
    print(f"  {lbl}: actual h={compute_homophily(data):.3f} "
          f"eigs={[round(float(v),4) for v in eigenvalues]}", flush=True)
    nfeat = data.x.size(1)
    nclass = data.num_classes
    for run in range(A.NUM_RUNS):
        tr, va, te = create_random_split(data.num_nodes, seed=42 + run)
        data.train_mask, data.val_mask, data.test_mask = tr, va, te
        for mname in A.MODEL_NAMES:
            set_seed(42)
            model = A.create_model(
                mname, nfeat, CFG["nhid"], nclass, CFG["nlayers"],
                CFG["heads"], CFG["drop_in"], CFG["drop"],
                init_type=CFG["init_type"], data=data)
            acc = train_and_evaluate(model, data, CFG, verbose=False)
            partB[lbl][mname].append(acc)
    means = {m: f"{np.mean(v)*100:.2f}+/-{np.std(v)*100:.2f}"
             for m, v in partB[lbl].items() if isinstance(v, list) and v}
    print(f"  {lbl}: {means}", flush=True)

if not SKIP_B:
    with open(f"{OUT}/e4_partB_signature_sweep.json", "w") as f:
        json.dump(partB, f, indent=1)
    print("Part B saved.", flush=True)

# ================= Part A: Fig.2 analog (long) =================
print("=" * 80)
print("E4 Part A: homophily sweep with extended registry")
print("=" * 80, flush=True)
results, D_metrics, actual_h, eigs, sig_used = A.run_performance_experiment(verbose=True)
out = {
    "results": {m: {str(h): v for h, v in hv.items()}
                for m, hv in results.items()},
    "actual_homophily": {str(k): float(v) for k, v in actual_h.items()},
    "signature_used": {str(k): list(v) for k, v in sig_used.items()},
}
with open(f"{OUT}/e4_partA_homophily_sweep.json", "w") as f:
    json.dump(out, f, indent=1)
print("E4 ALL DONE", flush=True)
