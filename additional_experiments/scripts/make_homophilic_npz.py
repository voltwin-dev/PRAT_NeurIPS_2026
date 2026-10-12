"""Build Platonov-harness npz files for Cora, Citeseer and PubMed.

The graph is preprocessed the way the standard-benchmark pipeline does it
(undirected, coalesced), and the ten splits are the ones that pipeline
generates for the homophilic datasets: 60/20/20 random splits with seed
42 + split index. Self-loops are left out of the stored edge list because the
harness adds them itself.
"""
import os
import sys

import numpy as np
from torch_geometric.datasets import Planetoid
from torch_geometric.utils import coalesce, remove_self_loops, to_undirected

sys.path.insert(0, "/home/sky/prat/PRAT_private")
from utils.utils import create_random_split  # noqa: E402

ROOT = "/home/sky/prat/PRAT_private/experiments/benchmark_data/data"
OUT = "/home/sky/prat/heterophilous-graphs/data"
NAMES = ["cora", "citeseer", "pubmed"]
N_SPLITS = 10


def main():
    for name in NAMES:
        data = Planetoid(root=os.path.join(ROOT, name), name=name)[0]
        n = data.num_nodes
        ei, _ = remove_self_loops(data.edge_index)
        ei = coalesce(to_undirected(ei, num_nodes=n), num_nodes=n)

        tr, va, te = [], [], []
        for s in range(N_SPLITS):
            a, b, c = create_random_split(n, seed=42 + s)
            tr.append(a.numpy())
            va.append(b.numpy())
            te.append(c.numpy())

        path = os.path.join(OUT, f"{name}.npz")
        np.savez(
            path,
            node_features=data.x.numpy().astype(np.float32),
            node_labels=data.y.numpy().astype(np.int64),
            edges=ei.t().numpy().astype(np.int64),
            train_masks=np.stack(tr),
            val_masks=np.stack(va),
            test_masks=np.stack(te),
        )
        print(f"[npz] {name}: N={n} E={ei.size(1)} C={int(data.y.max()) + 1} "
              f"train={int(tr[0].sum())} val={int(va[0].sum())} "
              f"test={int(te[0].sum())} -> {path}", flush=True)


if __name__ == "__main__":
    main()
