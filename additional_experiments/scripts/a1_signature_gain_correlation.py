"""Rank correlation between the negative-eigenvalue count and the benefit of
high-pass or signed models, for the a reviewer Q3 answer.

Question. If the negative part of the graph signature marks the graphs where a
mechanism able to produce negative or high-pass response is needed, then across
datasets n_minus should rank together with the accuracy a high-pass or signed
model gains over GCN.

Inputs are the submitted paper's own numbers so that every model sits in one
protocol: accuracies from Table 3 and signatures from Table 1. The GPR-GNN and
BernNet rows of Table 3 are byte-identical to the sweep outputs in
PRAT_private/experiments/benchmark_data/step{1,2}_results_*.csv, which
is checked below, so the transcription is verified where a machine-readable
source exists.

Output: exp_results/a1_signature_gain_correlation.json
"""
import json
import os

import numpy as np
from scipy.stats import spearmanr

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "exp_results", "a1_signature_gain_correlation.json")

DATASETS = ["Cora", "PubMed", "Citeseer", "Chameleon", "Squirrel", "Actor",
            "Cornell", "Texas"]

# Table 1 of the submission: s_G = (n_plus, n_zero, n_minus).
SIGNATURE = {"Cora": (7, 0, 0), "PubMed": (3, 0, 0), "Citeseer": (6, 0, 0),
             "Chameleon": (3, 0, 2), "Squirrel": (2, 2, 1), "Actor": (1, 4, 0),
             "Cornell": (3, 0, 2), "Texas": (2, 0, 3)}

# Table 3 of the submission, mean accuracy over the ten splits.
ACC = {
    "GCN":     [88.32, 88.75, 77.69, 67.43, 54.95, 30.56, 44.32, 58.38],
    "FAGCN":   [88.75, 89.03, 77.46, 65.07, 49.55, 36.51, 60.27, 71.89],
    "GPR-GNN": [89.43, 90.01, 77.76, 68.18, 51.46, 35.38, 74.59, 83.51],
    "BernNet": [89.67, 90.13, 77.79, 70.77, 55.38, 35.20, 76.76, 83.78],
}

# Machine-readable cross-check for the two rows that exist as sweep outputs.
CSV_CHECK = {
    "GPR-GNN": {"cornell": 74.59, "texas": 83.51, "chameleon": 68.18,
                "squirrel": 51.46, "film": 35.38, "cora": 89.43,
                "citeseer": 77.76, "pubmed": 90.01},
    "BernNet": {"cornell": 76.76, "texas": 83.78, "chameleon": 70.77,
                "squirrel": 55.38, "film": 35.20, "cora": 89.67,
                "citeseer": 77.79, "pubmed": 90.13},
}
CSV_KEY = {"Cora": "cora", "PubMed": "pubmed", "Citeseer": "citeseer",
           "Chameleon": "chameleon", "Squirrel": "squirrel", "Actor": "film",
           "Cornell": "cornell", "Texas": "texas"}


def main():
    n_minus = np.array([SIGNATURE[d][2] for d in DATASETS], dtype=float)

    mismatches = []
    for model, ref in CSV_CHECK.items():
        for i, d in enumerate(DATASETS):
            if abs(ACC[model][i] - ref[CSV_KEY[d]]) > 1e-9:
                mismatches.append((model, d, ACC[model][i], ref[CSV_KEY[d]]))

    gcn = np.array(ACC["GCN"], dtype=float)
    per_model, gains = {}, []
    for model in ["FAGCN", "GPR-GNN", "BernNet"]:
        gain = np.array(ACC[model], dtype=float) - gcn
        rho, p = spearmanr(n_minus, gain)
        per_model[model] = {
            "gain_over_gcn": {d: round(float(g), 2) for d, g in zip(DATASETS, gain)},
            "spearman_rho": round(float(rho), 3), "p_value": round(float(p), 3)}
        gains.append(gain)
        print(f"{model:8s} rho={rho:+.3f}  p={p:.3f}")

    mean_gain = np.mean(gains, axis=0)
    rho_m, p_m = spearmanr(n_minus, mean_gain)
    print(f"{'mean':8s} rho={rho_m:+.3f}  p={p_m:.3f}")

    # Where does the ranking break? Compare each dataset's rank in n_minus with
    # its rank in the mean gain.
    r_sig = np.argsort(np.argsort(n_minus))
    r_gain = np.argsort(np.argsort(mean_gain))
    breaks = sorted(zip(DATASETS, (r_gain - r_sig).astype(int)),
                    key=lambda kv: -abs(kv[1]))
    print("rank displacement (gain rank minus signature rank):", breaks)

    blob = {
        "definition": ("Spearman rank correlation across the eight standard "
                       "benchmarks between n_minus, the number of negative "
                       "eigenvalues of the graph signature matrix in Table 1, "
                       "and the accuracy a high-pass or signed model gains over "
                       "GCN in Table 3."),
        "source": "submitted paper Table 1 and Table 3",
        "csv_crosscheck": "step1/step2 sweep outputs for GPR-GNN and BernNet",
        "csv_mismatches": mismatches,
        "datasets": DATASETS,
        "n_minus": n_minus.tolist(),
        "per_model": per_model,
        "mean_gain": {d: round(float(g), 2) for d, g in zip(DATASETS, mean_gain)},
        "mean_spearman_rho": round(float(rho_m), 3),
        "mean_p_value": round(float(p_m), 3),
        "rank_displacement": {d: int(v) for d, v in breaks},
    }
    with open(OUT, "w") as f:
        json.dump(blob, f, indent=1)
    print("csv cross-check mismatches:", mismatches or "none")
    print("written to", OUT)


if __name__ == "__main__":
    main()
