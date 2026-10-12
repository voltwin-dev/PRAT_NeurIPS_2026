"""E1a: Graph signature stability under label sparsity and label noise.

For each dataset, perturb the split-0 training labels two ways:
  (a) sparsity: keep a random fraction p of the training nodes;
  (b) noise: flip a fraction eta of training labels to a random other class.
Recompute the graph signature matrix exactly as the harness does
(train-only nodes/edges, self-loops excluded, symmetrized) and compare the
eigenvalue vector and its inertia against the unperturbed reference.

Outputs one JSON with, per (dataset, condition): mean/std of
  - sign agreement rate vs reference (per-eigenvalue, tol-aware)
  - inertia (n+, n0, n-) with |lam| < 1e-4 * max|lam| treated as zero
  - relative L2 error of the eigenvalue vector
  - Spearman rank correlation of eigenvalues
Runs on CPU in minutes; no training involved.
"""
import json
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/sky/prat/heterophilous-graphs")
from datasets import Dataset  # noqa: E402

DATASETS = [
    "roman-empire", "amazon-ratings", "minesweeper", "tolokers", "questions",
    "actor", "chameleon", "squirrel", "cornell", "texas",
]
FRACTIONS = [0.05, 0.10, 0.25, 0.50, 1.00]
NOISES = [0.0, 0.10, 0.20, 0.30]
REPEATS = 100
ZERO_TOL_ABS = 1e-4  # paper Fig. 8 convention: |lam| < 1e-4 -> zero


def signature_eigs(labels, src, dst, train_ids, num_classes):
    train_set = np.zeros(len(labels), dtype=bool)
    train_set[train_ids] = True
    node_counts = np.zeros(num_classes)
    for c in range(num_classes):
        node_counts[c] = ((labels == c) & train_set).sum()
    m = train_set[src] & train_set[dst]
    s, d = src[m], dst[m]
    edge_mat = np.zeros((num_classes, num_classes))
    np.add.at(edge_mat, (labels[s], labels[d]), 1.0)
    sig = np.zeros((num_classes, num_classes))
    nz = np.outer(node_counts, node_counts)
    mask = (nz > 0) & (edge_mat > 0)
    sig[mask] = edge_mat[mask] / nz[mask]
    sig = 0.5 * (sig + sig.T)
    return np.sort(np.linalg.eigvalsh(sig))[::-1]


def inertia(eigs):
    tol = ZERO_TOL_ABS
    return (int((eigs > tol).sum()), int((np.abs(eigs) <= tol).sum()),
            int((eigs < -tol).sum()))


def sign_vec(eigs):
    tol = ZERO_TOL_ABS
    return np.where(eigs > tol, 1, np.where(eigs < -tol, -1, 0))


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    if ra.std() == 0 or rb.std() == 0:
        return 1.0 if np.allclose(ra, rb) else 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    rng = np.random.default_rng(0)
    out = {}
    for name in DATASETS:
        try:
            ds = Dataset(name=name, add_self_loops=True, device="cpu")
        except Exception as e:  # dataset npz missing on this node
            out[name] = {"error": str(e)}
            continue
        labels = ds.labels.cpu().numpy().astype(int)
        g_src, g_dst = ds.graph.edges()
        g_src, g_dst = g_src.cpu().numpy(), g_dst.cpu().numpy()
        m = g_src != g_dst
        g_src, g_dst = g_src[m], g_dst[m]
        train_ids = ds.train_idx_list[0].cpu().numpy()
        C = int(labels.max()) + 1
        ref = signature_eigs(labels, g_src, g_dst, train_ids, C)
        ref_sign = sign_vec(ref)
        rec = {"num_classes": C, "train_size": int(len(train_ids)),
               "ref_eigs": ref.tolist(), "ref_inertia": inertia(ref),
               "conditions": {}}

        conds = ([("frac", p) for p in FRACTIONS if p < 1.0]
                 + [("noise", e) for e in NOISES if e > 0.0])
        for kind, val in conds:
            aggs = {"sign_agree": [], "rel_l2": [], "spearman": [],
                    "inertia_match": [], "inertias": []}
            for _ in range(REPEATS):
                lab = labels.copy()
                tids = train_ids
                if kind == "frac":
                    k = max(C + 1, int(round(val * len(train_ids))))
                    tids = rng.choice(train_ids, size=min(k, len(train_ids)),
                                      replace=False)
                else:
                    nflip = int(round(val * len(train_ids)))
                    flip = rng.choice(train_ids, size=nflip, replace=False)
                    for i in flip:
                        choices = [c for c in range(C) if c != lab[i]]
                        lab[i] = rng.choice(choices)
                eigs = signature_eigs(lab, g_src, g_dst, tids, C)
                sv = sign_vec(eigs)
                aggs["sign_agree"].append(float((sv == ref_sign).mean()))
                aggs.setdefault("nneg_match", []).append(
                    float((sv == -1).sum() == (ref_sign == -1).sum()))
                aggs["rel_l2"].append(
                    float(np.linalg.norm(eigs - ref) / (np.linalg.norm(ref) + 1e-12)))
                aggs["spearman"].append(spearman(eigs, ref))
                ine = inertia(eigs)
                aggs["inertia_match"].append(float(ine == tuple(rec["ref_inertia"])))
                aggs["inertias"].append(ine)
            rec["conditions"][f"{kind}={val}"] = {
                k: (float(np.mean(v)), float(np.std(v)))
                for k, v in aggs.items() if k != "inertias"}
            rec["conditions"][f"{kind}={val}"]["inertias"] = aggs["inertias"]
        out[name] = rec
        print(f"[sig_stability] {name} done", flush=True)

    with open("/home/sky/prat/results/sig_stability_abs_v2.json", "w") as f:
        json.dump(out, f, indent=1)
    print("[sig_stability] ALL DONE", flush=True)


if __name__ == "__main__":
    main()
