"""Summarize the initialization controls and test them against PRAT.

For each dataset, compares every control against the signature initialization
on the shared ten splits with an exact paired Wilcoxon, and writes
exp_results/e10_init_controls.json.
"""
import glob
import json
import os

import numpy as np
import yaml
from scipy.stats import wilcoxon

RES = "results"
OUT = f"{RES}/e10_init_controls.json"

# reference runs already in exp_results (signature and positive-definite)
REFERENCE = {
    "roman": {"signature": "roman_empire_sig.yaml", "ones": "roman_empire_pos.yaml",
              "fixed": "roman_empire_fixed.yaml"},
    "chamfilt": {"signature": "chameleon_filtered_sig.yaml", "ones": "chameleon_filtered_pos.yaml",
                 "fixed": "chameleon_filtered_fixed.yaml"},
}


def load(path):
    with open(path) as f:
        d = yaml.safe_load(f)
    return d["test_metric_values"], d["test_metric_mean"], d["test_metric_std"]


report = {}
for ds, refs in REFERENCE.items():
    entry = {}
    base_values = None
    for name, fname in refs.items():
        path = os.path.join(RES, fname)
        if not os.path.exists(path):
            continue
        values, mean, std = load(path)
        entry[name] = {"mean": round(mean * 100, 2), "std": round(std * 100, 2)}
        if name == "signature":
            base_values = values
    for path in sorted(glob.glob(f"{RES}/init_{ds}_*.yaml")):
        name = os.path.basename(path)[len(f"init_{ds}_"):-len(".yaml")]
        values, mean, std = load(path)
        entry[name] = {"mean": round(mean * 100, 2), "std": round(std * 100, 2)}
        if base_values is not None and len(values) == len(base_values):
            diff = np.array(base_values) - np.array(values)
            stat = wilcoxon(base_values, values, method="exact") if np.any(diff) else None
            entry[name].update({
                "delta_vs_signature_pp": round(float(diff.mean()) * 100, 2),
                "splits_signature_wins": int((diff > 0).sum()),
                "p_value_vs_signature": round(float(stat.pvalue), 4) if stat else 1.0,
            })
    # average the random draws
    randoms = [k for k in entry if k.startswith("random")]
    if randoms:
        entry["random_mean_of_draws"] = {
            "mean": round(float(np.mean([entry[k]["mean"] for k in randoms])), 2),
            "n_draws": len(randoms),
            "per_draw": {k: entry[k]["mean"] for k in randoms},
        }
    report[ds] = entry
    print(f"=== {ds}")
    for k, v in entry.items():
        print(f"   {k:22s} {v}")

with open(OUT, "w") as f:
    json.dump(report, f, indent=1)
print(f"wrote {OUT}")
