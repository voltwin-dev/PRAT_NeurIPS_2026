"""Friedman test and mean ranks quoted in the significance analysis.

Inputs are the submitted tables as parsed by build_paper_tables.py, so nothing
here is hand transcribed. Writes exp_results/w2_friedman_ranks.json.
"""
import json

import numpy as np
from scipy.stats import friedmanchisquare, rankdata

TABLES = "results/paper_tables.json"
OUT = "results/w2_friedman_ranks.json"

tables = json.load(open(TABLES))
report = {"source": "exp_results/paper_tables.json (submitted Tables 3 and 4)"}

for key, label in [("table3", "standard suite"), ("table4", "Platonov suite")]:
    rows = tables[key]["rows"]
    models = list(rows)
    matrix = np.array([[cell[0] for cell in rows[m]] for m in models])  # models x datasets
    chi2, p = friedmanchisquare(*[matrix[i, :] for i in range(matrix.shape[0])])
    ranks = np.array([rankdata(-matrix[:, j]) for j in range(matrix.shape[1])])  # 1 = best
    mean_rank = ranks.mean(axis=0)
    order = np.argsort(mean_rank)
    report[key] = {
        "label": label,
        "n_datasets": int(matrix.shape[1]),
        "n_models": int(matrix.shape[0]),
        "chi2": round(float(chi2), 3),
        "p_value": float(p),
        "mean_ranks": {models[i]: round(float(mean_rank[i]), 3) for i in order},
    }
    print(f"{label}: chi2={chi2:.3f} p={p:.3g} "
          f"(N={matrix.shape[1]}, k={matrix.shape[0]})")
    for i in order[:3]:
        print(f"    {models[i]:<12} {mean_rank[i]:.3f}")

with open(OUT, "w") as f:
    json.dump(report, f, indent=1)
print(f"wrote {OUT}")
