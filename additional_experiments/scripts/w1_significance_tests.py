"""Per-dataset significance tests behind the significance analysis.

Two kinds of test, chosen by what the data allows.

Welch's t is used where only a mean and a standard deviation over the ten
splits are available, which is the case whenever the comparison partner is
quoted from the submitted tables. Inputs are Table 3 and Table 4 of the
submission, with n = 10 per side and the standard deviations read as sample
standard deviations.

An exact paired Wilcoxon signed-rank test is used wherever per-split values
exist on both sides, which holds for the ablation variants and for the GAT-sep
rerun stored under exp_results/.

Output: exp_results/w1_significance_tests.json
"""
import glob
import json
import os

import numpy as np
import yaml
from scipy.stats import ttest_ind_from_stats, wilcoxon

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, "exp_results")
OUT = os.path.join(RES, "w1_significance_tests.json")
N = 10

# (label, ours mean/std, theirs name, theirs mean/std, source table)
WELCH_PAIRS = [
    ("roman-empire PRAT vs GAT-sep", 90.08, 0.62, "GAT-sep", 88.75, 0.41, "Table 4"),
    ("tolokers PRAT vs GAT-sep", 85.04, 0.48, "GAT-sep", 83.78, 0.43, "Table 4"),
    ("amazon-ratings PRAT vs SAGE", 53.78, 0.66, "SAGE", 53.63, 0.39, "Table 4"),
    ("cham-filt PRAT vs FAGCN", 42.69, 2.66, "FAGCN", 41.90, 2.72, "Table 4"),
    ("Citeseer PRAT vs BernNet", 78.06, 1.37, "BernNet", 77.79, 1.38, "Table 3"),
    ("Actor PRAT vs FAGCN", 37.26, 1.44, "FAGCN", 36.51, 1.02, "Table 3"),
]


def paired_from_yaml(tag_a, tag_b):
    """Exact paired Wilcoxon over the shared splits of two stored runs."""
    out = {}
    for path in sorted(glob.glob(os.path.join(RES, f"*_{tag_a}.yaml"))):
        ds = os.path.basename(path)[: -len(f"_{tag_a}.yaml")]
        other = os.path.join(RES, f"{ds}_{tag_b}.yaml")
        if not os.path.exists(other):
            continue
        a = yaml.safe_load(open(path))["test_metric_values"]
        b = yaml.safe_load(open(other))["test_metric_values"]
        if len(a) != len(b):
            continue
        diff = np.array(a) - np.array(b)
        if np.allclose(diff, 0):
            continue
        stat, p = wilcoxon(a, b)
        out[ds] = {"mean_diff_pp": round(float(np.mean(diff) * 100), 2),
                   "splits_favouring_first": int((diff > 0).sum()),
                   "n_splits": len(a), "p_value": round(float(p), 4)}
    return out


def main():
    welch = {}
    for lbl, m1, s1, name2, m2, s2, src in WELCH_PAIRS:
        t, p = ttest_ind_from_stats(m1, s1, N, m2, s2, N, equal_var=False)
        welch[lbl] = {"ours": m1, "theirs": m2, "partner": name2,
                      "source": src, "t": round(float(t), 3),
                      "p_value": float(f"{p:.3g}")}
        print(f"{lbl:34s} t={t:+6.2f}  p={p:.3g}")

    paired = {"PRAT vs PRAT_pos": paired_from_yaml("sig", "pos"),
              "PRAT vs PRAT_fixed": paired_from_yaml("sig", "fixed")}
    for k, v in paired.items():
        print(f"\n{k}")
        for ds, r in v.items():
            print(f"  {ds:20s} {r['mean_diff_pp']:+5.2f}pp  "
                  f"{r['splits_favouring_first']}/{r['n_splits']}  p={r['p_value']}")

    with open(OUT, "w") as f:
        json.dump({"welch": {"note": "Welch's t from mean, sd and n=10 per side; "
                                     "inputs are the submitted tables",
                             "results": welch},
                   "paired_wilcoxon": {"note": "exact paired signed-rank over the "
                                               "shared splits of stored per-split runs",
                                       "results": paired}}, f, indent=1)
    print("\nwritten to", OUT)


if __name__ == "__main__":
    main()
