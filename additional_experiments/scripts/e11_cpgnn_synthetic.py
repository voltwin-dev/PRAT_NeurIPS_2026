"""E11: CPGNN on the synthetic study.

CPGNN estimates a class compatibility matrix explicitly, so it is the control
that separates "the generator's class-connectivity information is enough" from
"that information has to enter the metric". Same generator, same fixed
configuration, same data seed, same split seeds and the same five runs as the
other synthetic models, at the five homophily levels of the reported table and
the three signatures of the signature study.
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
from models.model import CPGNNModel  # noqa: E402
from utils.utils import create_random_split, set_seed, train_and_evaluate  # noqa: E402

OUT = "/home/sky/prat/results"
A.MODEL_CLASSES.update({"CPGNN": CPGNNModel})
MODEL = "CPGNN"
DATA_CONFIG, CFG = A.DATA_CONFIG, A.MODEL_CONFIG
H_LEVELS = [0.1, 0.3, 0.5, 0.7, 0.9]
SIGS = [(5, 0, 0), (4, 0, 1), (3, 0, 2)]


def run_on(data):
    accs = []
    data = A.preprocess_edges(data)
    for run in range(A.NUM_RUNS):
        tr, va, te = create_random_split(data.num_nodes, seed=42 + run)
        data.train_mask, data.val_mask, data.test_mask = tr, va, te
        set_seed(42)
        model = A.create_model(MODEL, data.x.size(1), CFG["nhid"],
                               data.num_classes, CFG["nlayers"], CFG["heads"],
                               CFG["drop_in"], CFG["drop"],
                               init_type=CFG["init_type"], data=data)
        accs.append(train_and_evaluate(model, data, CFG, verbose=False))
    return accs


out = {"config": CFG, "partA": {}, "partB": {}}

print("=== Part A: homophily levels ===", flush=True)
for h in H_LEVELS:
    # exactly the generator call the reported homophily sweep uses
    data, eigenvalues, sig = A.select_custom_signature_for_homophily(
        homophily_ratio=h, seed=42)
    if data is None:
        print(f"  h={h}: generation failed", flush=True)
        continue
    accs = run_on(data)
    out["partA"][str(h)] = accs
    print(f"  h={h} sig={sig} actual_h={compute_homophily(data):.3f} "
          f"{np.mean(accs)*100:.2f}+/-{np.std(accs)*100:.2f}", flush=True)

print("=== Part B: signatures at h=0.5 ===", flush=True)
for sig in SIGS:
    lbl = f"{sig[0]}p-{sig[2]}n"
    data, eigenvalues = generate_synthetic_heterophilic_dataset_with_signature(
        n=DATA_CONFIG["n"], m=DATA_CONFIG["m"],
        num_classes=DATA_CONFIG["num_classes"], m1=DATA_CONFIG["m1"],
        m2=DATA_CONFIG["m2"], num_edges=DATA_CONFIG["num_edges"],
        homophily_ratio=0.5, target_signature=sig,
        feature_noise_std=DATA_CONFIG["feature_noise_std"], seed=42)
    accs = run_on(data)
    out["partB"][lbl] = accs
    print(f"  {lbl}: {np.mean(accs)*100:.2f}+/-{np.std(accs)*100:.2f}", flush=True)

with open(f"{OUT}/e11_cpgnn_synthetic.json", "w") as f:
    json.dump(out, f, indent=1)
print("E11 CPGNN SYNTHETIC DONE", flush=True)
