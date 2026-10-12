"""Single-config PRAT eval driver for autoresearch HPO.

Reads a YAML config + dataset name, trains PRAT with the given hyperparameters
on `n_val_splits` data splits, returns mean validation/test metric.

This replaces the Optuna search loop in train_prat_hpo_v2.py: autoresearch
expects to control the search externally (one config per cycle), so this
script just evaluates one config and writes results as YAML.

Usage:
    python train_single_config.py \\
        --dataset roman-empire \\
        --config-yaml /path/to/config.yaml \\
        --n-val-splits 3 \\
        --output-yaml /path/to/results.yaml \\
        [--final-eval-splits 10]

The config YAML is expected to contain the hyperparameters used by the
PRAT model. See `baseline_*.yaml` files in the autoresearch task for the
exact schema.
"""

from __future__ import annotations

import argparse
import os
from typing import List

import numpy as np
import torch
import yaml
from sklearn.metrics import roc_auc_score
from torch.cuda.amp import GradScaler, autocast

from datasets import Dataset
from model import Model
from train import compute_signature_eigenvalues
from utils import get_lr_scheduler_with_warmup, get_parameter_groups


# ---------------------------------------------------------------------------
# Single training run
# ---------------------------------------------------------------------------


def _is_binary(dataset: Dataset) -> bool:
    """Platonov's Dataset uses num_targets=1 for 2-class problems (BCE)."""
    return dataset.num_targets == 1


def _val_test_metrics(
    model: torch.nn.Module,
    dataset: Dataset,
    amp: bool,
):
    """Compute val and test metric matching dataset.metric (acc or ROC AUC)."""
    model.eval()
    with torch.no_grad(), autocast(enabled=amp):
        logits = model(graph=dataset.graph, x=dataset.node_features)

    if _is_binary(dataset):
        # logits shape (N,), labels are 0/1 floats; sigmoid not strictly
        # required for ROC AUC since it is rank-based, but we keep
        # raw logits as the score (sklearn handles arbitrary monotone scores).
        y_val = dataset.labels[dataset.val_idx].cpu().numpy()
        s_val = logits[dataset.val_idx].cpu().numpy()
        y_test = dataset.labels[dataset.test_idx].cpu().numpy()
        s_test = logits[dataset.test_idx].cpu().numpy()
        val_metric = float(roc_auc_score(y_true=y_val, y_score=s_val))
        test_metric = float(roc_auc_score(y_true=y_test, y_score=s_test))
    else:
        preds = logits.argmax(axis=1)
        val_metric = float(
            (preds[dataset.val_idx] == dataset.labels[dataset.val_idx]).float().mean().item()
        )
        test_metric = float(
            (preds[dataset.test_idx] == dataset.labels[dataset.test_idx]).float().mean().item()
        )

    return val_metric, test_metric


def _train_one_split(
    dataset: Dataset,
    sig_eigenvalues: np.ndarray,
    num_classes: int,
    cfg: dict,
    device: str,
    amp: bool,
    eval_every: int,
    patience: int,
):
    """Train PRAT on the current dataset.cur_data_split and return the best
    (val, test_at_best_val) pair under early stopping on val metric.
    """
    torch.manual_seed(cfg.get("seed", 42))

    model = Model(
        model_name="PRAT",
        num_layers=cfg["num_layers"],
        input_dim=dataset.num_node_features,
        hidden_dim=cfg["hidden_dim"],
        output_dim=dataset.num_targets,
        hidden_dim_multiplier=cfg["hidden_dim_multiplier"],
        num_heads=cfg["num_heads"],
        normalization=cfg["normalization"],
        dropout=cfg["dropout"],
        num_classes=num_classes,
        signature_eigenvalues=sig_eigenvalues,
        init_type=cfg.get("init_type", "signature"),
        freeze_metric=cfg.get("freeze_metric", False),
        init_seed=cfg.get("init_seed", 0),
    ).to(device)

    parameter_groups = get_parameter_groups(model)
    optimizer = torch.optim.AdamW(
        parameter_groups, lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    scaler = GradScaler(enabled=amp)
    scheduler = get_lr_scheduler_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=None,
        num_steps=cfg["num_steps"],
        warmup_proportion=cfg["warmup_proportion"],
    )

    best_val = -float("inf")
    best_test = -float("inf")
    no_improve_steps = 0

    for step in range(1, cfg["num_steps"] + 1):
        model.train()
        with autocast(enabled=amp):
            logits = model(graph=dataset.graph, x=dataset.node_features)
            loss = dataset.loss_fn(
                input=logits[dataset.train_idx],
                target=dataset.labels[dataset.train_idx],
            )
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()

        if step % eval_every == 0 or step == cfg["num_steps"]:
            val_metric, test_metric = _val_test_metrics(model, dataset, amp)
            if val_metric > best_val:
                best_val = val_metric
                best_test = test_metric
                no_improve_steps = 0
            else:
                no_improve_steps += eval_every
            if no_improve_steps >= patience:
                break

    return best_val, best_test


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, type=str)
    parser.add_argument("--config-yaml", required=True, type=str)
    parser.add_argument(
        "--n-val-splits",
        default=3,
        type=int,
        help="Number of data splits to average over (HPO mode).",
    )
    parser.add_argument(
        "--final-eval-splits",
        default=0,
        type=int,
        help="If > 0, ignore --n-val-splits and run on all available splits "
        "(min(this, dataset.num_data_splits)) for final 10-split eval.",
    )
    parser.add_argument("--output-yaml", required=True, type=str)
    parser.add_argument("--device", default="cuda:0", type=str)
    parser.add_argument("--amp", action="store_true", default=False)
    parser.add_argument("--eval-every", default=10, type=int)
    parser.add_argument("--patience", default=200, type=int)
    parser.add_argument(
        "--split0-signature",
        action="store_true",
        default=False,
        help="Estimate the signature once from split 0 and reuse it across every split. This "
        "reproduces the Platonov numbers reported in the paper, which were produced this way. "
        "The default re-estimates per split, so no label outside the current split is read.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    with open(args.config_yaml) as f:
        cfg = yaml.safe_load(f)

    # PRAT requires self-loops (matches train.py)
    dataset = Dataset(name=args.dataset, add_self_loops=True, device=args.device)

    sig_eigenvalues = compute_signature_eigenvalues(dataset)
    # CRITICAL: PRAT's D matrix is sized to actual number of classes,
    # NOT dataset.num_targets (which is 1 for 2-class BCE problems).
    num_classes = int(dataset.labels.max().item()) + 1

    print(f"[single_config] dataset={args.dataset} num_classes={num_classes} "
          f"num_targets={dataset.num_targets} metric={dataset.metric} "
          f"sig_eigenvalues={sig_eigenvalues.tolist()}", flush=True)

    if args.final_eval_splits > 0:
        n_splits = min(args.final_eval_splits, dataset.num_data_splits)
        print(f"[single_config] final-eval mode: {n_splits} splits", flush=True)
    else:
        n_splits = min(args.n_val_splits, dataset.num_data_splits)
        print(f"[single_config] HPO mode: {n_splits} splits", flush=True)

    val_metrics: List[float] = []
    test_metrics: List[float] = []
    split_sigs: List[List[float]] = []

    for split in range(n_splits):
        dataset.cur_data_split = split
        if args.split0_signature:
            split_sig = sig_eigenvalues
        else:
            split_sig = compute_signature_eigenvalues(dataset, split=split)
            print(f"[single_config] split {split} sig_eigenvalues={split_sig.tolist()}", flush=True)
        split_sigs.append([float(v) for v in split_sig])
        val_m, test_m = _train_one_split(
            dataset=dataset,
            sig_eigenvalues=split_sig,
            num_classes=num_classes,
            cfg=cfg,
            device=args.device,
            amp=args.amp,
            eval_every=args.eval_every,
            patience=args.patience,
        )
        val_metrics.append(val_m)
        test_metrics.append(test_m)
        print(f"[single_config] split {split}: val={val_m:.4f} test={test_m:.4f}", flush=True)
        # Free GPU caches between splits.
        torch.cuda.empty_cache()

    val_arr = np.asarray(val_metrics, dtype=np.float64)
    test_arr = np.asarray(test_metrics, dtype=np.float64)

    results = {
        "dataset": args.dataset,
        "metric": dataset.metric,
        "n_splits": n_splits,
        "config": cfg,
        "val_metric_mean": float(val_arr.mean()),
        "val_metric_std": float(val_arr.std(ddof=1)) if n_splits > 1 else 0.0,
        "test_metric_mean": float(test_arr.mean()),
        "test_metric_std": float(test_arr.std(ddof=1)) if n_splits > 1 else 0.0,
        "val_metric_values": val_metrics,
        "test_metric_values": test_metrics,
        "per_split_signature": not bool(args.split0_signature),
        "sig_eigenvalues_per_split": split_sigs,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.output_yaml)) or ".", exist_ok=True)
    with open(args.output_yaml, "w") as f:
        yaml.safe_dump(results, f, sort_keys=False)

    print(f"[single_config] DONE: val_mean={results['val_metric_mean']:.4f} "
          f"test_mean={results['test_metric_mean']:.4f} "
          f"saved to {args.output_yaml}", flush=True)


if __name__ == "__main__":
    main()
