"""W5: label-free initialization proof of concept (feedback item, Tier 2).

Two label-free inits, trained with the paper config on 10 splits:
  identity: uninformed uniform-positive init (eigenvalue vector = ones);
            passes through the harness 'signature' path with std=0 fallback,
            so Lambda stays sign-unconstrained during training.
  kmeans:   pseudo-labels from k-means on raw node features (no ground-truth
            labels anywhere), signature computed from split-0 training nodes
            with those pseudo-labels.
Reports recovery relative to the label-based initialization.
"""
import argparse
import json
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, "/home/sky/prat/heterophilous-graphs")
from datasets import Dataset                      # noqa: E402
from train_single_config import _train_one_split  # noqa: E402

sys.path.insert(0, "/home/sky/prat")
from sig_stability_abs_v2 import signature_eigs   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--config-yaml", required=True)
    ap.add_argument("--kind", required=True, choices=["identity", "kmeans"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", type=int, default=10)
    args = ap.parse_args()

    with open(args.config_yaml) as f:
        cfg = yaml.safe_load(f)
    dev = "cuda:0"
    ds = Dataset(name=args.dataset, add_self_loops=True, device=dev)
    labels = ds.labels.cpu().numpy().astype(int)
    C = int(labels.max()) + 1

    if args.kind == "identity":
        sig = np.ones(C)
    else:
        from sklearn.cluster import KMeans
        feats = ds.node_features.cpu().numpy()
        km = KMeans(n_clusters=C, n_init=10, random_state=42).fit(feats)
        pseudo = km.labels_.astype(int)
        src, dst = ds.graph.edges()
        src, dst = src.cpu().numpy(), dst.cpu().numpy()
        m = src != dst
        train_ids = ds.train_idx_list[0].cpu().numpy()
        sig = signature_eigs(pseudo, src[m], dst[m], train_ids, C)
    print(f"[labelfree] {args.dataset} {args.kind} "
          f"eigs={np.round(sig, 5).tolist()}", flush=True)

    n = min(args.splits, ds.num_data_splits)
    tests = []
    for split in range(n):
        ds.cur_data_split = split
        _, t = _train_one_split(dataset=ds, sig_eigenvalues=sig,
                                num_classes=C, cfg=cfg, device=dev,
                                amp=False, eval_every=1, patience=2000)
        tests.append(t)
        print(f"[labelfree] split {split}: test={t:.4f}", flush=True)
        torch.cuda.empty_cache()

    out = {"dataset": args.dataset, "kind": args.kind,
           "sig_eigenvalues": np.asarray(sig, float).tolist(),
           "test_mean": float(np.mean(tests)),
           "test_std": float(np.std(tests, ddof=1)), "test_values": tests}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"[labelfree] DONE {args.dataset} {args.kind} "
          f"test={out['test_mean']:.4f}+/-{out['test_std']:.4f}", flush=True)


if __name__ == "__main__":
    main()
