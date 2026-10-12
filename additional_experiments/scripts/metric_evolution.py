"""E2: Track the learned metric D (Lambda diagonal) during PRAT training.

Trains PRAT with the paper's best config on the given dataset (split 0,
seed 42) and logs, every LOG_EVERY steps, per-layer summaries of D:
fraction of positive/negative entries, mean magnitude per sign group,
cosine similarity to the initialization, and the raw D values at
{0, 25, 50, 100}% of training. Answers "does the learned metric preserve
the predicted signature during training" and "how does it evolve".
"""
import argparse
import json
import sys

import numpy as np
import torch
import yaml
from torch.cuda.amp import GradScaler, autocast

sys.path.insert(0, "/root/heterophilous-graphs")
from datasets import Dataset            # noqa: E402
from model import Model                 # noqa: E402
from train import compute_signature_eigenvalues  # noqa: E402
from utils import get_lr_scheduler_with_warmup, get_parameter_groups  # noqa: E402

LOG_EVERY = 10


def d_summary(model, D_init):
    layers = []
    for i, rm in enumerate(model.residual_modules):
        D = rm.module.D.detach().cpu().numpy()
        Di = D_init[i]
        flat, flat_i = D.ravel(), Di.ravel()
        cos = float(np.dot(flat, flat_i) /
                    ((np.linalg.norm(flat) * np.linalg.norm(flat_i)) + 1e-12))
        layers.append({
            "frac_pos": float((flat > 0).mean()),
            "frac_neg": float((flat < 0).mean()),
            "mean_pos": float(flat[flat > 0].mean()) if (flat > 0).any() else 0.0,
            "mean_neg": float(flat[flat < 0].mean()) if (flat < 0).any() else 0.0,
            "cos_to_init": cos,
            "max_drift": float(np.abs(flat - flat_i).max()),
        })
    return layers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--config-yaml", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(args.config_yaml) as f:
        cfg = yaml.safe_load(f)
    dev = "cuda:0"
    ds = Dataset(name=args.dataset, add_self_loops=True, device=dev)
    sig = compute_signature_eigenvalues(ds)
    C = int(ds.labels.max().item()) + 1
    ds.cur_data_split = 0
    torch.manual_seed(cfg.get("seed", 42))

    model = Model(model_name="PRAT", num_layers=cfg["num_layers"],
                  input_dim=ds.num_node_features, hidden_dim=cfg["hidden_dim"],
                  output_dim=ds.num_targets,
                  hidden_dim_multiplier=cfg["hidden_dim_multiplier"],
                  num_heads=cfg["num_heads"], normalization=cfg["normalization"],
                  dropout=cfg["dropout"], num_classes=C,
                  signature_eigenvalues=sig,
                  init_type=cfg.get("init_type", "signature")).to(dev)

    D_init = [rm.module.D.detach().cpu().numpy().copy()
              for rm in model.residual_modules]
    opt = torch.optim.AdamW(get_parameter_groups(model), lr=cfg["lr"],
                            weight_decay=cfg["weight_decay"])
    scaler = GradScaler(enabled=False)
    sched = get_lr_scheduler_with_warmup(
        optimizer=opt, num_warmup_steps=None, num_steps=cfg["num_steps"],
        warmup_proportion=cfg["warmup_proportion"])

    log = {"dataset": args.dataset, "sig_eigenvalues": sig.tolist(),
           "steps": [], "snapshots": {}}
    log["snapshots"]["step_0"] = [d.tolist() for d in D_init]
    marks = {int(cfg["num_steps"] * f): f"pct_{int(f*100)}"
             for f in (0.25, 0.5, 1.0)}

    for step in range(1, cfg["num_steps"] + 1):
        model.train()
        with autocast(enabled=False):
            logits = model(graph=ds.graph, x=ds.node_features)
            loss = ds.loss_fn(input=logits[ds.train_idx],
                              target=ds.labels[ds.train_idx])
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sched.step()
        if step % LOG_EVERY == 0 or step == cfg["num_steps"]:
            log["steps"].append({"step": step, "loss": float(loss.item()),
                                 "layers": d_summary(model, D_init)})
        if step in marks:
            log["snapshots"][marks[step]] = [
                rm.module.D.detach().cpu().numpy().tolist()
                for rm in model.residual_modules]

    with open(args.out, "w") as f:
        json.dump(log, f)
    print(f"[metric_evolution] {args.dataset} DONE -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
