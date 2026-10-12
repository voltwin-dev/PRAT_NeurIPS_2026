"""E12: measured training cost of PRAT against GAT and GT on the two largest
Platonov graphs (a reviewer asked for overhead on large graphs, not asymptotics).

Same backbone, same width, same depth, same graph and the same optimizer step,
so the only difference is the attention module. Reports milliseconds per
training step and peak allocated GPU memory.
"""
import json
import os
import sys
import time

import torch

# Dataset() reads data/<name>.npz relative to the working directory
os.chdir("/home/sky/prat/heterophilous-graphs")
sys.path.insert(0, "/home/sky/prat/heterophilous-graphs")
from datasets import Dataset  # noqa: E402
from model import Model       # noqa: E402
from train import compute_signature_eigenvalues  # noqa: E402

OUT = "/home/sky/prat/results/e12_compute_profile.json"
DEVICE = "cuda:0"
WARMUP, MEASURE = 20, 60

# the configurations behind the paper's PRAT rows for these two datasets
CONFIGS = {
    "tolokers": dict(hidden_dim=128, num_layers=4, num_heads=4,
                     hidden_dim_multiplier=2, dropout=0.1),
    "questions": dict(hidden_dim=512, num_layers=5, num_heads=8,
                      hidden_dim_multiplier=0.5, dropout=0.2),
}
MODELS = ["PRAT", "GAT", "GT"]

report = {}
for ds_name, cfg in CONFIGS.items():
    dataset = Dataset(name=ds_name, add_self_loops=True, device=DEVICE,
                      use_sgc_features=False, use_identity_features=False,
                      use_adjacency_features=False,
                      do_not_use_original_features=False)
    sig = compute_signature_eigenvalues(dataset)
    num_classes = int(dataset.labels.max().item()) + 1
    report[ds_name] = {"nodes": int(dataset.graph.num_nodes()),
                       "edges": int(dataset.graph.num_edges()),
                       "config": cfg, "models": {}}

    for model_name in MODELS:
        torch.manual_seed(42)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(DEVICE)
        model = Model(model_name=model_name, num_layers=cfg["num_layers"],
                      input_dim=dataset.num_node_features,
                      hidden_dim=cfg["hidden_dim"],
                      output_dim=dataset.num_targets,
                      hidden_dim_multiplier=cfg["hidden_dim_multiplier"],
                      num_heads=cfg["num_heads"], normalization="LayerNorm",
                      dropout=cfg["dropout"], num_classes=num_classes,
                      signature_eigenvalues=sig, init_type="signature").to(DEVICE)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
        n_params = sum(p.numel() for p in model.parameters())

        def step():
            model.train()
            logits = model(graph=dataset.graph, x=dataset.node_features)
            loss = dataset.loss_fn(input=logits[dataset.train_idx],
                                   target=dataset.labels[dataset.train_idx])
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        for _ in range(WARMUP):
            step()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(MEASURE):
            step()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / MEASURE * 1000.0
        peak = torch.cuda.max_memory_allocated(DEVICE) / 2 ** 20

        report[ds_name]["models"][model_name] = {
            "ms_per_step": round(ms, 2),
            "peak_mem_MiB": round(peak, 1),
            "parameters": int(n_params),
        }
        print(ds_name, model_name, report[ds_name]["models"][model_name], flush=True)
        del model, optimizer
        torch.cuda.empty_cache()

    base = report[ds_name]["models"]["GAT"]
    for m in MODELS:
        r = report[ds_name]["models"][m]
        r["time_vs_GAT"] = round(r["ms_per_step"] / base["ms_per_step"], 3)
        r["mem_vs_GAT"] = round(r["peak_mem_MiB"] / base["peak_mem_MiB"], 3)

with open(OUT, "w") as f:
    json.dump(report, f, indent=1)
print("E12 COMPUTE PROFILE DONE")
