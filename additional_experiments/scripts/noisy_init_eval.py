"""E1b: PRAT accuracy when the signature init is computed from sparse or
noisy training labels.

Reuses the harness training loop (train_single_config._train_one_split)
but supplies externally perturbed signature eigenvalues, so ONLY the
initialization is corrupted; training labels stay clean. 10-split eval.
"""
import argparse
import json
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, "/root/heterophilous-graphs")
from datasets import Dataset                     # noqa: E402
from train_single_config import _train_one_split  # noqa: E402

sys.path.insert(0, "/root")
from sig_stability import signature_eigs          # noqa: E402


def perturbed_sig(ds, kind, val, rng):
    labels = ds.labels.cpu().numpy().astype(int)
    src, dst = ds.graph.edges()
    src, dst = src.cpu().numpy(), dst.cpu().numpy()
    m = src != dst
    src, dst = src[m], dst[m]
    train_ids = ds.train_idx_list[0].cpu().numpy()
    C = int(labels.max()) + 1
    if kind == "frac":
        k = max(C + 1, int(round(val * len(train_ids))))
        train_ids = rng.choice(train_ids, size=min(k, len(train_ids)),
                               replace=False)
    elif kind == "noise":
        lab = labels.copy()
        nflip = int(round(val * len(train_ids)))
        flip = rng.choice(train_ids, size=nflip, replace=False)
        for i in flip:
            lab[i] = rng.choice([c for c in range(C) if c != lab[i]])
        labels = lab
    return signature_eigs(labels, src, dst, train_ids, C), C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--config-yaml", required=True)
    ap.add_argument("--kind", required=True, choices=["frac", "noise", "clean"])
    ap.add_argument("--val", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", type=int, default=10)
    args = ap.parse_args()

    with open(args.config_yaml) as f:
        cfg = yaml.safe_load(f)
    dev = "cuda:0"
    ds = Dataset(name=args.dataset, add_self_loops=True, device=dev)
    rng = np.random.default_rng(cfg.get("seed", 42))
    if args.kind == "clean":
        sig, C = perturbed_sig(ds, "frac", 1.0, rng)
    else:
        sig, C = perturbed_sig(ds, args.kind, args.val, rng)
    print(f"[noisy_init] {args.dataset} {args.kind}={args.val} "
          f"eigs={np.round(sig, 5).tolist()}", flush=True)

    n = min(args.splits, ds.num_data_splits)
    vals, tests = [], []
    for split in range(n):
        ds.cur_data_split = split
        v, t = _train_one_split(dataset=ds, sig_eigenvalues=sig,
                                num_classes=C, cfg=cfg, device=dev,
                                amp=False, eval_every=1, patience=2000)
        vals.append(v)
        tests.append(t)
        print(f"[noisy_init] split {split}: val={v:.4f} test={t:.4f}",
              flush=True)
        torch.cuda.empty_cache()

    out = {"dataset": args.dataset, "kind": args.kind, "val": args.val,
           "sig_eigenvalues": sig.tolist(),
           "test_mean": float(np.mean(tests)),
           "test_std": float(np.std(tests, ddof=1)),
           "test_values": tests, "val_values": vals}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"[noisy_init] DONE {args.dataset} {args.kind}={args.val} "
          f"test={out['test_mean']:.4f}+/-{out['test_std']:.4f}", flush=True)


if __name__ == "__main__":
    main()
