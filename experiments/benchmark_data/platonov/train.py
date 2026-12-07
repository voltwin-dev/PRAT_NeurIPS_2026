# Adapted from https://github.com/yandex-research/heterophilous-graphs
# (MIT License, Copyright (c) 2023-present Yandex Research). See LICENSE in this directory.
# The PRAT additions in this file are SolverX's and are covered by the SolverX Non-Commercial Research License in the root LICENSE.
import argparse
import numpy as np
from tqdm import tqdm

import torch
from torch.cuda.amp import autocast, GradScaler

from model import Model
from datasets import Dataset
from utils import Logger, get_parameter_groups, get_lr_scheduler_with_warmup


def compute_signature_eigenvalues(dataset, split):
    """Compute graph signature eigenvalues from one split's training labels (self-loops excluded).

    Only the training nodes of `split` contribute, so no validation or test label of that split
    reaches the initialization.
    """
    graph = dataset.graph
    labels = dataset.labels.cpu()
    train_idx = dataset.train_idx_list[split].cpu()

    # Get edges from DGL graph (already bidirectional from Dataset)
    src, dst = graph.edges()
    src, dst = src.cpu(), dst.cpu()

    # Remove self-loops for signature computation
    mask = src != dst
    src, dst = src[mask], dst[mask]

    # Use only training labels for computing signature
    num_classes = int(labels.max().item()) + 1
    train_set = set(train_idx.numpy().tolist())

    # Count node distribution per class (train only)
    node_counts = np.zeros(num_classes)
    for c in range(num_classes):
        node_counts[c] = ((labels == c) & torch.tensor(
            [i in train_set for i in range(len(labels))]
        )).sum().item()

    # Count edge distribution between classes (train edges only)
    edge_mat = np.zeros((num_classes, num_classes))
    for s, d in zip(src.numpy(), dst.numpy()):
        if s in train_set and d in train_set:
            c_s, c_d = labels[s].item(), labels[d].item()
            edge_mat[int(c_s)][int(c_d)] += 1

    # Build signature matrix: S_G[j,k] = edge_count[j,k] / (node_count[j] * node_count[k])
    sig_mat = np.zeros((num_classes, num_classes))
    for j in range(num_classes):
        for k in range(num_classes):
            if node_counts[j] > 0 and node_counts[k] > 0 and edge_mat[j][k] > 0:
                sig_mat[j][k] = edge_mat[j][k] / (node_counts[j] * node_counts[k])

    # Symmetrize
    sig_mat = 0.5 * (sig_mat + sig_mat.T)

    # Eigenvalues
    eigenvalues = np.linalg.eigvalsh(sig_mat)
    eigenvalues = np.sort(eigenvalues)[::-1]

    return eigenvalues


# PRAT and its two Table 13 ablation variants, all built from the same PRAT module: PRAT_pos keeps
# D (the paper's Lambda) positive definite (softplus, starting at a scaled identity) and PRAT_fixed
# freezes D at its signature initialization.
PRAT_VARIANTS = {
    'PRAT': {},
    'PRAT_pos': {'init_type': 'ones'},
    'PRAT_fixed': {'freeze_lambda': True},
}


def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--name', type=str, default=None, help='Experiment name. If None, model name is used.')
    parser.add_argument('--save_dir', type=str, default='experiments', help='Base directory for saving information.')
    parser.add_argument('--dataset', type=str, default='roman-empire',
                        choices=['roman-empire', 'amazon-ratings', 'minesweeper', 'tolokers', 'questions',
                                 'squirrel', 'squirrel-directed', 'squirrel-filtered', 'squirrel-filtered-directed',
                                 'chameleon', 'chameleon-directed', 'chameleon-filtered', 'chameleon-filtered-directed',
                                 'actor', 'texas', 'texas-4-classes', 'cornell', 'wisconsin'])

    # model architecture
    parser.add_argument('--model', type=str, default='GT-sep',
                        choices=['ResNet', 'GCN', 'SAGE', 'GAT', 'GAT-sep', 'GT', 'GT-sep',
                                 'PRAT', 'PRAT_pos', 'PRAT_fixed'])
    parser.add_argument('--num_layers', type=int, default=5)
    parser.add_argument('--hidden_dim', type=int, default=512)
    parser.add_argument('--hidden_dim_multiplier', type=float, default=1)
    parser.add_argument('--num_heads', type=int, default=8)
    parser.add_argument('--normalization', type=str, default='LayerNorm', choices=['None', 'LayerNorm', 'BatchNorm'])

    # regularization
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--weight_decay', type=float, default=0)

    # training parameters
    parser.add_argument('--lr', type=float, default=3e-5)
    parser.add_argument('--num_steps', type=int, default=1000)
    parser.add_argument('--num_warmup_steps', type=int, default=None,
                        help='If None, warmup_proportion is used instead.')
    parser.add_argument('--warmup_proportion', type=float, default=0, help='Only used if num_warmup_steps is None.')

    # node feature augmentation
    parser.add_argument('--use_sgc_features', default=False, action='store_true')
    parser.add_argument('--use_identity_features', default=False, action='store_true')
    parser.add_argument('--use_adjacency_features', default=False, action='store_true')
    parser.add_argument('--do_not_use_original_features', default=False, action='store_true')

    parser.add_argument('--num_runs', type=int, default=10)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--amp', default=False, action='store_true')
    parser.add_argument('--verbose', default=False, action='store_true')

    args = parser.parse_args()

    if args.name is None:
        args.name = args.model

    return args


def train_step(model, dataset, optimizer, scheduler, scaler, amp=False):
    model.train()

    with autocast(enabled=amp):
        logits = model(graph=dataset.graph, x=dataset.node_features)
        loss = dataset.loss_fn(input=logits[dataset.train_idx], target=dataset.labels[dataset.train_idx])

    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad()
    scheduler.step()


@torch.no_grad()
def evaluate(model, dataset, amp=False):
    model.eval()

    with autocast(enabled=amp):
        logits = model(graph=dataset.graph, x=dataset.node_features)

    metrics = dataset.compute_metrics(logits)

    return metrics


def main():
    args = get_args()

    torch.manual_seed(0)

    dataset = Dataset(name=args.dataset,
                      add_self_loops=(args.model in ['GCN', 'GAT', 'GT'] or args.model in PRAT_VARIANTS),
                      device=args.device,
                      use_sgc_features=args.use_sgc_features,
                      use_identity_features=args.use_identity_features,
                      use_adjacency_features=args.use_adjacency_features,
                      do_not_use_original_features=args.do_not_use_original_features)

    # PRAT's metric D has one entry per class. dataset.num_targets is 1 for binary tasks
    # (a single BCE logit), so the class count is taken from the labels instead.
    num_classes = None
    if args.model in PRAT_VARIANTS:
        num_classes = int(dataset.labels.max().item()) + 1

    logger = Logger(args, metric=dataset.metric, num_data_splits=dataset.num_data_splits)

    for run in range(1, args.num_runs + 1):
        # The signature is re-estimated for every run from the split that run trains on.
        signature_eigenvalues = None
        # PRAT_pos starts from a scaled identity and does not use the signature.
        if args.model in ('PRAT', 'PRAT_fixed'):
            signature_eigenvalues = compute_signature_eigenvalues(dataset, split=dataset.cur_data_split)
            print(f'Split {dataset.cur_data_split + 1} signature eigenvalues: {signature_eigenvalues}')

        model = Model(model_name='PRAT' if args.model in PRAT_VARIANTS else args.model,
                      num_layers=args.num_layers,
                      input_dim=dataset.num_node_features,
                      hidden_dim=args.hidden_dim,
                      output_dim=dataset.num_targets,
                      hidden_dim_multiplier=args.hidden_dim_multiplier,
                      num_heads=args.num_heads,
                      normalization=args.normalization,
                      dropout=args.dropout,
                      num_classes=num_classes,
                      signature_eigenvalues=signature_eigenvalues,
                      **PRAT_VARIANTS.get(args.model, {}))

        model.to(args.device)

        parameter_groups = get_parameter_groups(model)
        optimizer = torch.optim.AdamW(parameter_groups, lr=args.lr, weight_decay=args.weight_decay)
        scaler = GradScaler(enabled=args.amp)
        scheduler = get_lr_scheduler_with_warmup(optimizer=optimizer, num_warmup_steps=args.num_warmup_steps,
                                                 num_steps=args.num_steps, warmup_proportion=args.warmup_proportion)

        logger.start_run(run=run, data_split=dataset.cur_data_split + 1)
        with tqdm(total=args.num_steps, desc=f'Run {run}', disable=args.verbose) as progress_bar:
            for step in range(1, args.num_steps + 1):
                train_step(model=model, dataset=dataset, optimizer=optimizer, scheduler=scheduler,
                           scaler=scaler, amp=args.amp)
                metrics = evaluate(model=model, dataset=dataset, amp=args.amp)
                logger.update_metrics(metrics=metrics, step=step)

                progress_bar.update()
                progress_bar.set_postfix({metric: f'{value:.2f}' for metric, value in metrics.items()})

        logger.finish_run()
        model.cpu()
        dataset.next_data_split()

    logger.print_metrics_summary()


if __name__ == '__main__':
    main()
