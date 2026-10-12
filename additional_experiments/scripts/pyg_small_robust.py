"""W2p: E1b/E2 on the small WebKB graphs (texas, cornell), PyG pipeline.

Feedback item 3: the corrupted-init robustness (E1b) and metric-evolution
(E2) experiments previously covered only large graphs; the risky regime is
exactly the small graphs where the signature estimate itself degrades.

Design: self-controlled comparison under one fixed configuration (the paper's
Table 9 synthetic config, suitable for these sizes): train PRAT on the 10 Pei
splits with the initialization computed from (a) clean training labels,
(b) 10% of training labels, (c) 30% label noise, (d) uninformed identity,
(e) k-means pseudo-labels (label-free). Training labels stay clean in all
conditions; only the init changes. For E2 we log per-epoch sign patterns of
D on split 0 to see whether training corrects a corrupted initialization.
"""
import copy
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/sky/prat/PRAT_private")
os.chdir("/home/sky/prat/PRAT_private/experiments/benchmark_data")
sys.path.insert(0, ".")

from hyperparams_tuning import get_data                    # noqa: E402
from models.model import PRATModel                          # noqa: E402
from utils.utils import set_seed, train_and_evaluate        # noqa: E402

OUT = "/home/sky/prat/results"
os.makedirs(OUT, exist_ok=True)

CFG = {"nhid": 64, "nlayers": 2, "heads": 8, "drop_in": 0.6, "drop": 0.6,
       "lr": 0.002, "weight_decay": 5e-4, "epochs": 1000, "patience": 100}
RNG = np.random.default_rng(42)


def corrupt_for_init(data, kind):
    """Return a data copy whose labels/mask are perturbed for init only."""
    d = copy.deepcopy(data)
    tr = d.train_mask.nonzero(as_tuple=True)[0].numpy()
    C = int(d.y.max()) + 1
    if kind == "clean":
        return d
    if kind == "frac10":
        keep = RNG.choice(tr, size=max(C + 1, int(round(0.1 * len(tr)))),
                          replace=False)
        m = torch.zeros_like(d.train_mask)
        m[keep] = True
        d.train_mask = m
        return d
    if kind == "noise30":
        y = d.y.clone()
        flip = RNG.choice(tr, size=int(round(0.3 * len(tr))), replace=False)
        for i in flip:
            choices = [c for c in range(C) if c != int(y[i])]
            y[i] = int(RNG.choice(choices))
        d.y = y
        return d
    if kind == "kmeans":
        from sklearn.cluster import KMeans
        km = KMeans(n_clusters=C, n_init=10, random_state=42).fit(d.x.numpy())
        d.y = torch.tensor(km.labels_, dtype=torch.long)
        return d
    raise ValueError(kind)


def make_model(data_init, data, kind):
    set_seed(42)
    m = PRATModel(nfeat=data.x.size(1), nhid=CFG["nhid"],
                  nclass=int(data.y.max()) + 1, nlayers=CFG["nlayers"],
                  heads=CFG["heads"], drop_in=CFG["drop_in"],
                  drop=CFG["drop"], init_type="signature", data=data_init)
    if kind == "identity":
        with torch.no_grad():
            for conv in m.convs:
                if hasattr(conv, "D"):
                    conv.D.fill_(1.0 / np.sqrt(conv.D.size(-1)))
    return m


def d_signs(model):
    return [np.sign(c.D.detach().cpu().numpy()).tolist()
            for c in model.convs if hasattr(c, "D")]


def evolution_run(data_init, data, kind, dataset):
    """Single split-0 training run with per-epoch D sign logging."""
    dev = torch.device("cuda")
    model = make_model(data_init, data, kind).to(dev)
    d = data.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=CFG["lr"],
                           weight_decay=CFG["weight_decay"])
    ref = d_signs(model)
    traj = []
    best_val, patience = 0, 0
    for ep in range(CFG["epochs"]):
        model.train()
        opt.zero_grad()
        out = model(d)
        F.cross_entropy(out[d.train_mask], d.y[d.train_mask]).backward()
        opt.step()
        if ep % 10 == 0:
            cur = d_signs(model)
            agree = float(np.mean([np.mean(np.array(a) == np.array(b))
                                   for a, b in zip(cur, ref)]))
            traj.append({"epoch": ep, "sign_agree_vs_init": agree})
        model.eval()
        with torch.no_grad():
            val = (model(d).argmax(1)[d.val_mask] == d.y[d.val_mask]).float().mean().item()
        if val > best_val:
            best_val, patience = val, 0
        else:
            patience += 1
        if patience >= CFG["patience"]:
            break
    return {"dataset": dataset, "kind": kind, "final_signs": d_signs(model),
            "init_signs": ref, "trajectory": traj, "stopped_epoch": ep}


def main():
    results = {}
    for name in ["texas", "cornell"]:
        results[name] = {}
        for kind in ["clean", "frac10", "noise30", "identity", "kmeans"]:
            accs = []
            for split in range(10):
                data = get_data(name, split=split)
                init_source = data if kind in ("clean", "identity") \
                    else corrupt_for_init(data, kind)
                model = make_model(init_source, data, kind)
                acc = train_and_evaluate(model, data, CFG, verbose=False)
                accs.append(acc)
            results[name][kind] = {
                "mean": float(np.mean(accs)), "std": float(np.std(accs, ddof=1)),
                "values": accs}
            print(f"[pyg_small] {name} {kind}: "
                  f"{np.mean(accs)*100:.2f}+/-{np.std(accs, ddof=1)*100:.2f}",
                  flush=True)
        # E2 evolution on split 0, clean vs noisy init.
        # Fetch fresh CPU data per kind: evolution_run moves tensors to CUDA
        # in place, which would break corrupt_for_init on the next iteration.
        for kind in ["clean", "noise30"]:
            data0 = get_data(name, split=0)
            init_source = data0 if kind == "clean" else corrupt_for_init(data0, kind)
            results[name][f"evolution_{kind}"] = evolution_run(
                init_source, data0, kind, name)
            print(f"[pyg_small] {name} evolution_{kind} logged", flush=True)

    with open(f"{OUT}/pyg_small_robust.json", "w") as f:
        json.dump(results, f)
    print("[pyg_small] ALL DONE", flush=True)


if __name__ == "__main__":
    main()
