import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from torch_geometric.utils import add_remaining_self_loops, to_undirected, coalesce
from torch_geometric.datasets import Planetoid, WikipediaNetwork, WebKB, Actor
import matplotlib.cm as cm
import warnings
warnings.filterwarnings('ignore')
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

from utils.utils import *
from models.model import (
    PRATModel, ScaledDotModel, GATModel, GATv2Model,
    GCNModel, SAGEModel, GINModel,
    CPGNNModel, FAGCNModel, BernNetModel, GPRGNNModel, H2GCNModel,
    MODEL_CLASSES, get_model_class,
)


# ============== Utility Functions ==============
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def format_params(num_params):
    if num_params >= 1e6:
        return f"{num_params/1e6:.2f}M"
    elif num_params >= 1e3:
        return f"{num_params/1e3:.1f}K"
    else:
        return str(num_params)


def preprocess_graph(data):
    edge_index = data.edge_index
    num_nodes = data.num_nodes
    edge_index = to_undirected(edge_index, num_nodes=num_nodes)
    edge_index = coalesce(edge_index, num_nodes=num_nodes)
    edge_index, _ = add_remaining_self_loops(edge_index, num_nodes=num_nodes)
    data.edge_index = edge_index
    return data


# ============== Dataset Configs ==============
DEFAULT_HP = {
    'nhid': 64,
    'nlayers': 2,
    'heads': 8,
    'drop_in': 0.5,
    'drop': 0.5,
    'lr': 5e-3,
    'weight_decay': 5e-4,
    'epochs': 1000,
    'patience': 100,
}

# Default per-dataset hyperparameters. All datasets share the same defaults
# below; users should override these via --config-yaml or CLI flags. The
# best-tuned hyperparameters that produced the numbers in our paper are NOT
# bundled here intentionally so that users see the model's behaviour at
# generic settings before tuning.
DATASET_CONFIGS = {
    name: dict(DEFAULT_HP)
    for name in ['cornell', 'texas', 'chameleon', 'squirrel', 'film',
                 'cora', 'citeseer', 'pubmed']
}

# ============== Data Loading ==============
def get_data(name, split=0):
    path = './data/' + name

    if name in ['cora', 'citeseer', 'pubmed']:
        dataset = Planetoid(root=path, name=name)
    elif name in ['chameleon', 'squirrel']:
        dataset = WikipediaNetwork(root=path, name=name)
    elif name in ['cornell', 'texas']:
        dataset = WebKB(root=path, name=name)
    elif name == 'film':
        dataset = Actor(root=path)

    data = dataset[0]
    data = preprocess_graph(data)

    if name in ['cora', 'citeseer', 'pubmed']:
        return data

    if name in ['chameleon', 'squirrel']:
        splits_file = np.load(f'{path}/{name}/geom_gcn/raw/{name}_split_0.6_0.2_{split}.npz')
    elif name in ['cornell', 'texas']:
        splits_file = np.load(f'{path}/{name}/raw/{name}_split_0.6_0.2_{split}.npz')
    elif name == 'film':
        splits_file = np.load(f'{path}/raw/{name}_split_0.6_0.2_{split}.npz')

    data.train_mask = torch.tensor(splits_file['train_mask'], dtype=torch.bool)
    data.val_mask = torch.tensor(splits_file['val_mask'], dtype=torch.bool)
    data.test_mask = torch.tensor(splits_file['test_mask'], dtype=torch.bool)

    return data


def parse_model_name(model_name):
    """
    Parse model name string to get model class and extra kwargs.

    Args:
        model_name: Model name string (e.g., 'PRAT_sig', 'PRAT_pos', 'PRAT_fixed', 'GATConv')

    Returns:
        tuple: (model_class, extra_kwargs)
    """
    if model_name == 'PRAT_sig':
        return PRATModel, {'init_type': 'signature'}
    elif model_name in ('PRAT_pos', 'PRAT_ones'):
        # Table 5 ablation: softplus keeps D (the paper's Lambda) positive definite, starting at a
        # scaled identity. 'PRAT_ones' is the older name of the same variant.
        return PRATModel, {'init_type': 'ones'}
    elif model_name == 'PRAT_fixed':
        # Table 5 ablation: D (the paper's Lambda) is frozen at its signature initialization.
        return PRATModel, {'init_type': 'signature', 'freeze_lambda': True}
    elif model_name == 'PRAT':
        return PRATModel, {'init_type': 'signature'}
    elif model_name == 'ScaledDot':
        return ScaledDotModel, {}
    elif model_name == 'GATConv':
        return GATModel, {}
    elif model_name == 'GATv2Conv':
        return GATv2Model, {}
    elif model_name == 'GCN':
        return GCNModel, {}
    elif model_name == 'GIN':
        return GINModel, {}
    elif model_name == 'CPGNN':
        return CPGNNModel, {}
    elif model_name == 'FAGCN':
        return FAGCNModel, {}
    else:
        # Every other baseline (GAT, GATv2, SAGE, BernNet, GPR-GNN, H2GCN, ...) is looked up in
        # the registry of models/model.py and built with its constructor defaults.
        return get_model_class(model_name), {}


def create_model(model_name, nfeat, nhid, nclass, nlayers, heads, drop_in, drop, data=None):
    """
    Create model instance by name.

    Args:
        model_name: Model name string (e.g., 'PRAT_sig', 'GATConv')
        nfeat: Input feature dimension
        nhid: Hidden dimension
        nclass: Number of output classes
        nlayers: Number of layers
        heads: Number of attention heads
        drop_in: Input dropout rate
        drop: Hidden layer dropout rate
        data: PyG Data object (needed for PRAT, CPGNN)

    Returns:
        Model instance
    """
    model_class, extra_kwargs = parse_model_name(model_name)

    # Common kwargs
    kwargs = {
        'nfeat': nfeat,
        'nhid': nhid,
        'nclass': nclass,
        'nlayers': nlayers,
        'heads': heads,
        'drop_in': drop_in,
        'drop': drop,
    }

    # Add data for models that need it
    if model_class in [PRATModel, CPGNNModel]:
        kwargs['data'] = data

    # Add extra kwargs
    kwargs.update(extra_kwargs)

    return model_class(**kwargs)


# ============== Main Experiment ==============
def run_experiment(model_list=None, verbose=True):
    """
    Args:
        model_list: List of model names (strings).
                    If None, uses default list.
                    e.g., ['PRAT_sig', 'GATConv', 'GCN']
    """
    set_seed(42)

    # 1. Set the model list (use defaults if none supplied)
    default_models = ['PRAT_sig', 'PRAT_ones']
    model_names = model_list if model_list is not None else default_models

    datasets_hetero = ['squirrel','cornell', 'texas', 'chameleon',  'film']
    datasets_homo = ['cora', 'citeseer', 'pubmed']
    all_datasets = datasets_hetero + datasets_homo

    results = {ds: {m: [] for m in model_names} for ds in all_datasets}
    params_info = {ds: {} for ds in all_datasets}

    # Storage for PRAT-family D metrics
    prat_models = [m for m in model_names if 'PRAT' in m]
    D_metrics_results = {ds: {m: {} for m in prat_models} for ds in all_datasets}

    print("=" * 80)
    print(f"EXPERIMENT: Model Comparison ({len(model_names)} models)")
    print(f"Models: {', '.join(model_names)}")
    print("=" * 80)

    # Heterophilic datasets
    for ds_name in datasets_hetero:
        config = DATASET_CONFIGS[ds_name]

        print(f"\n{'='*70}")
        print(f"Dataset: {ds_name.upper()}")
        print(f"Config: nhid={config['nhid']}, nlayers={config['nlayers']}, "
              f"heads={config['heads']}, drop={config['drop']}, lr={config['lr']}")
        print('='*70)

        for split_idx in range(10):
            data = get_data(ds_name, split=split_idx)
            nfeat = data.x.size(1)
            nclass = data.y.max().item() + 1

            if verbose and split_idx == 0:
                print(f"Nodes: {data.num_nodes}, Edges: {data.edge_index.size(1)}, "
                      f"Features: {nfeat}, Classes: {nclass}")

            split_results = {}

            for model_name in model_names:
                set_seed(42)

                model = create_model(
                    model_name, nfeat, config['nhid'], nclass, config['nlayers'],
                    config['heads'], config['drop_in'], config['drop'], data=data
                )

                if split_idx == 0:
                    params_info[ds_name][model_name] = count_parameters(model)

                if verbose and split_idx == 0:
                    num_params = count_parameters(model)
                    print(f"\n--- {model_name} ({format_params(num_params)}) (Split {split_idx}) ---")

                # For PRAT-family models, also return the trained model so we can extract the D metric
                if model_name in prat_models:
                    acc, trained_model = train_and_evaluate(
                        model, data, config,
                        verbose=(verbose and split_idx == 0),
                        return_model=True
                    )
                    # Only store the D metric from the first split
                    if split_idx == 0:
                        D_metrics = extract_D_metrics(trained_model)
                        D_metrics_results[ds_name][model_name] = {layer_idx: D for layer_idx, D in D_metrics}

                        print(f"  {model_name} D metrics:")
                        for layer_idx, D in D_metrics:
                            pos_ratio = (D > 0).mean() * 100
                            neg_ratio = (D < 0).mean() * 100
                            print(f"    Layer {layer_idx}: shape={D.shape}, mean={D.mean():.4f}, "
                                  f"pos={pos_ratio:.1f}%, neg={neg_ratio:.1f}%")
                else:
                    acc = train_and_evaluate(
                        model, data, config,
                        verbose=(verbose and split_idx == 0),
                        return_model=False
                    )

                results[ds_name][model_name].append(acc)
                split_results[model_name] = acc

            best_model = max(split_results, key=split_results.get)
            best_acc = split_results[best_model]

            print(f"Split {split_idx} completed - Best: {best_model} ({best_acc*100:.1f}%)")

    # Homophilic datasets
    for ds_name in datasets_homo:
        config = DATASET_CONFIGS[ds_name]

        print(f"\n{'='*70}")
        print(f"Dataset: {ds_name.upper()}")
        print(f"Config: nhid={config['nhid']}, nlayers={config['nlayers']}, "
              f"heads={config['heads']}, drop={config['drop']}, lr={config['lr']}")
        print('='*70)

        data = get_data(ds_name)
        nfeat = data.x.size(1)
        nclass = data.y.max().item() + 1

        if verbose:
            print(f"Nodes: {data.num_nodes}, Edges: {data.edge_index.size(1)}, "
                  f"Features: {nfeat}, Classes: {nclass}")

        for split_idx in range(10):
            (train_mask, val_mask, test_mask) = create_random_split(data.num_nodes, seed=42+split_idx)
            data.train_mask = train_mask
            data.val_mask = val_mask
            data.test_mask = test_mask

            split_results = {}

            for model_name in model_names:
                set_seed(42)

                model = create_model(
                    model_name, nfeat, config['nhid'], nclass, config['nlayers'],
                    config['heads'], config['drop_in'], config['drop'], data=data
                )

                if split_idx == 0:
                    params_info[ds_name][model_name] = count_parameters(model)

                if verbose and split_idx == 0:
                    num_params = count_parameters(model)
                    print(f"\n--- {model_name} ({format_params(num_params)}) (Split {split_idx}) ---")

                if model_name in prat_models:
                    acc, trained_model = train_and_evaluate(
                        model, data, config,
                        verbose=(verbose and split_idx == 0),
                        return_model=True
                    )
                    if split_idx == 0:
                        D_metrics = extract_D_metrics(trained_model)
                        D_metrics_results[ds_name][model_name] = {layer_idx: D for layer_idx, D in D_metrics}

                        print(f"  {model_name} D metrics:")
                        for layer_idx, D in D_metrics:
                            pos_ratio = (D > 0).mean() * 100
                            neg_ratio = (D < 0).mean() * 100
                            print(f"    Layer {layer_idx}: shape={D.shape}, mean={D.mean():.4f}, "
                                  f"pos={pos_ratio:.1f}%, neg={neg_ratio:.1f}%")
                else:
                    acc = train_and_evaluate(
                        model, data, config,
                        verbose=(verbose and split_idx == 0),
                        return_model=False
                    )

                results[ds_name][model_name].append(acc)
                split_results[model_name] = acc

            best_model = max(split_results, key=split_results.get)
            best_acc = split_results[best_model]

            print(f"Split {split_idx} completed - Best: {best_model} ({best_acc*100:.1f}%)")

    return results, params_info, D_metrics_results, model_names


def print_results(results, params_info, model_names):
    print("\n" + "="*140)
    print("FINAL RESULTS (Test Accuracy: mean ± std)")
    print("="*140)

    header = f"{'Dataset':<12}"
    col_width = max(16, 120 // len(model_names)) # auto-adjust column width
    for m in model_names:
        header += f"{m:^{col_width}}"
    print(header)
    print("-"*140)

    print("[ Heterophilic ]")
    for ds_name in ['cornell', 'texas', 'chameleon', 'squirrel', 'film']:
        row = f"{ds_name:<12}"
        best_acc = 0
        best_model = ""
        for m in model_names:
            accs = results[ds_name][m]
            mean_acc = np.mean(accs) * 100
            std_acc = np.std(accs) * 100
            if mean_acc > best_acc:
                best_acc = mean_acc
                best_model = m
            row += f"{mean_acc:.2f}±{std_acc:.2f}".center(col_width)
        print(row + f"  Best: {best_model}")

    print("-"*140)
    print("[ Homophilic ]")
    for ds_name in ['cora', 'citeseer', 'pubmed']:
        row = f"{ds_name:<12}"
        best_acc = 0
        best_model = ""
        for m in model_names:
            accs = results[ds_name][m]
            mean_acc = np.mean(accs) * 100
            std_acc = np.std(accs) * 100
            if mean_acc > best_acc:
                best_acc = mean_acc
                best_model = m
            row += f"{mean_acc:.2f}±{std_acc:.2f}".center(col_width)
        print(row + f"  Best: {best_model}")

    print("="*140)

    # Summary
    print("\n" + "="*80)
    print("SUMMARY: Average performance by attention type")
    print("="*80)

    for ds_type, ds_list in [("Heterophilic", ['cornell', 'texas', 'chameleon', 'squirrel', 'film']),
                             ("Homophilic", ['cora', 'citeseer', 'pubmed'])]:
        print(f"\n{ds_type} datasets:")
        for m in model_names:
            avg_acc = np.mean([np.mean(results[ds][m]) for ds in ds_list]) * 100
            avg_params = np.mean([params_info[ds][m] for ds in ds_list])
            print(f"  {m:12}: {avg_acc:.1f}% ({format_params(int(avg_params))})")

    # Win count
    print("\n" + "="*80)
    print("WIN COUNT: Number of datasets where each model achieved best performance")
    print("="*80)

    win_count = {m: 0 for m in model_names}

    for ds_name in results.keys():
        best_acc = 0
        best_model = ""
        for m in model_names:
            mean_acc = np.mean(results[ds_name][m])
            if mean_acc > best_acc:
                best_acc = mean_acc
                best_model = m
        win_count[best_model] += 1

    for model_name, count in sorted(win_count.items(), key=lambda x: -x[1]):
        bar = "█" * count
        print(f"  {model_name:18}: {count} wins {bar}")


def print_D_metrics_summary(D_metrics_results, model_names):
    prat_models = [m for m in model_names if 'PRAT' in m]
    if not prat_models:
        return

    print("\n" + "="*140)
    print("D METRIC SUMMARY - Layer-wise")
    print("="*140)

    header = f"{'Dataset':<12} {'Model':<12} {'Layer':>6} {'Heads':>6} {'d_k':>6} {'Mean':>8} {'Std':>8} {'Min':>8} {'Max':>8} {'Pos%':>8} {'Neg%':>8}"
    print(header)
    print("-"*140)

    for ds_name in ['cornell', 'texas', 'chameleon', 'squirrel', 'film', 'cora', 'citeseer', 'pubmed']:
        for prat_type in prat_models:
            if ds_name not in D_metrics_results or prat_type not in D_metrics_results[ds_name]:
                continue
            if len(D_metrics_results[ds_name][prat_type]) == 0:
                continue

            for layer_idx, D in sorted(D_metrics_results[ds_name][prat_type].items()):
                pos_ratio = (D > 0).mean() * 100
                neg_ratio = (D < 0).mean() * 100
                print(f"{ds_name:<12} {prat_type:<12} {layer_idx:>6} {D.shape[0]:>6} {D.shape[1]:>6} {D.mean():>8.4f} {D.std():>8.4f} "
                      f"{D.min():>8.4f} {D.max():>8.4f} {pos_ratio:>7.1f}% {neg_ratio:>7.1f}%")

    print("="*140)


def plot_results(results, params_info, model_names):
    # [Mod] Dynamic Color Generation
    num_models = len(model_names)
    # Use a colormap to generate distinct colors
    cmap = cm.get_cmap('tab10' if num_models <= 10 else 'jet', num_models)
    colors = [cmap(i) for i in range(num_models)]

    datasets_hetero = ['cornell', 'texas', 'chameleon', 'squirrel', 'film']
    datasets_homo = ['cora', 'citeseer', 'pubmed']
    all_datasets = datasets_hetero + datasets_homo

    # Figure 1: per-dataset performance comparison (bar chart)
    fig, axes = plt.subplots(1, 2, figsize=(18, 5))

    ax1 = axes[0]
    x = np.arange(len(datasets_hetero))
    # [Mod] Bar width calculation
    width = 0.8 / num_models

    for i, m in enumerate(model_names):
        means = [np.mean(results[ds][m]) * 100 for ds in datasets_hetero]
        stds = [np.std(results[ds][m]) * 100 for ds in datasets_hetero]
        # [Mod] Bar positioning
        offset = (i - num_models/2) * width + width/2
        ax1.bar(x + offset, means, width, label=m, color=colors[i], yerr=stds, capsize=2)

    ax1.set_xlabel('Dataset')
    ax1.set_ylabel('Test Accuracy (%)')
    ax1.set_title('Heterophilic Datasets')
    ax1.set_xticks(x)
    ax1.set_xticklabels(datasets_hetero)
    ax1.legend(loc='upper right', fontsize=7)
    ax1.grid(axis='y', alpha=0.3)

    ax2 = axes[1]
    x = np.arange(len(datasets_homo))

    for i, m in enumerate(model_names):
        means = [np.mean(results[ds][m]) * 100 for ds in datasets_homo]
        stds = [np.std(results[ds][m]) * 100 for ds in datasets_homo]
        # [Mod] Bar positioning
        offset = (i - num_models/2) * width + width/2
        ax2.bar(x + offset, means, width, label=m, color=colors[i], yerr=stds, capsize=2)

    ax2.set_xlabel('Dataset')
    ax2.set_ylabel('Test Accuracy (%)')
    ax2.set_title('Homophilic Datasets')
    ax2.set_xticks(x)
    ax2.set_xticklabels(datasets_homo)
    ax2.legend(loc='upper right', fontsize=7)
    ax2.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig('performance_comparison_bar.png', dpi=150, bbox_inches='tight')
    plt.show()

    # Figure 2: mean performance comparison
    fig, ax = plt.subplots(figsize=(max(10, num_models*1.5), 6))

    x = np.arange(len(model_names))
    width = 0.35

    hetero_means = [np.mean([np.mean(results[ds][m]) for ds in datasets_hetero]) * 100 for m in model_names]
    homo_means = [np.mean([np.mean(results[ds][m]) for ds in datasets_homo]) * 100 for m in model_names]

    bars1 = ax.bar(x - width/2, hetero_means, width, label='Heterophilic', color='#e74c3c', alpha=0.8)
    bars2 = ax.bar(x + width/2, homo_means, width, label='Homophilic', color='#3498db', alpha=0.8)

    ax.set_xlabel('Attention Type')
    ax.set_ylabel('Average Test Accuracy (%)')
    ax.set_title('Average Performance: Heterophilic vs Homophilic')
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=45 if num_models > 5 else 0)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    for bar in bars1:
        height = bar.get_height()
        ax.annotate(f'{height:.1f}', xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8)
    for bar in bars2:
        height = bar.get_height()
        ax.annotate(f'{height:.1f}', xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    plt.savefig('performance_comparison_avg.png', dpi=150, bbox_inches='tight')
    plt.show()

    # Figure 3: Heatmap
    fig, ax = plt.subplots(figsize=(max(10, num_models*1.2), 8))

    data_matrix = np.array([[np.mean(results[ds][m]) * 100 for m in model_names] for ds in all_datasets])

    im = ax.imshow(data_matrix, cmap='RdYlGn', aspect='auto', vmin=20, vmax=90)

    ax.set_xticks(np.arange(len(model_names)))
    ax.set_yticks(np.arange(len(all_datasets)))
    ax.set_xticklabels(model_names, rotation=45 if num_models > 5 else 0)
    ax.set_yticklabels(all_datasets)

    for i in range(len(all_datasets)):
        for j in range(len(model_names)):
            text = ax.text(j, i, f'{data_matrix[i, j]:.1f}',
                          ha="center", va="center", color="black", fontsize=9)

    ax.axhline(y=4.5, color='white', linewidth=3)
    ax.set_title('Test Accuracy (%) - All Datasets')

    cbar = ax.figure.colorbar(im, ax=ax)
    cbar.ax.set_ylabel('Accuracy (%)', rotation=-90, va="bottom")

    plt.tight_layout()
    plt.savefig('performance_heatmap.png', dpi=150, bbox_inches='tight')
    plt.show()

    print("\nPerformance plots saved: performance_comparison_bar.png, performance_comparison_avg.png, performance_heatmap.png")


def plot_D_metrics(D_metrics_results, results, model_names):
    datasets_hetero = ['cornell', 'texas', 'chameleon', 'squirrel', 'film']
    datasets_homo = ['cora', 'citeseer', 'pubmed']
    all_datasets = datasets_hetero + datasets_homo

    prat_types = [m for m in model_names if 'PRAT' in m]
    if not prat_types:
        return

    # Dynamic colors for PRAT types
    cmap = cm.get_cmap('viridis', len(prat_types))
    prat_colors = {t: cmap(i) for i, t in enumerate(prat_types)}

    # ==================== Figure 1: D Histogram ====================
    fig, axes = plt.subplots(2, 4, figsize=(18, 10))
    axes = axes.flatten()

    for idx, ds_name in enumerate(all_datasets):
        ax = axes[idx]

        for prat_type in prat_types:
            if ds_name not in D_metrics_results or prat_type not in D_metrics_results[ds_name]:
                continue
            if len(D_metrics_results[ds_name][prat_type]) == 0:
                continue

            all_D = []
            for layer_idx, D in sorted(D_metrics_results[ds_name][prat_type].items()):
                all_D.append(D.flatten())

            if all_D:
                all_D = np.concatenate(all_D)
                test_acc = np.mean(results[ds_name][prat_type]) * 100
                ax.hist(all_D, bins=50, alpha=0.5, label=f'{prat_type} ({test_acc:.1f}%)',
                        color=prat_colors[prat_type], edgecolor='black', linewidth=0.3)

        ax.axvline(x=0, color='red', linestyle='--', linewidth=1.5)
        ax.set_xlabel('D value')
        ax.set_ylabel('Frequency')
        ax.set_title(f'{ds_name.upper()}')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('D_metric_histogram.png', dpi=150, bbox_inches='tight')
    plt.show()

    # ==================== Figure 2: pos/neg ratio comparison ====================
    if len(prat_types) <= 2: # Bar chart is good for few models
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        for ax_idx, (ds_type, ds_list) in enumerate([('Heterophilic', datasets_hetero), ('Homophilic', datasets_homo)]):
            ax = axes[ax_idx]

            # Prepare data
            data_map = {gt: {'pos': [], 'neg': []} for gt in prat_types}
            x_labels = []

            for ds_name in ds_list:
                x_labels.append(ds_name)
                for gt in prat_types:
                    pos, neg = 0, 0
                    if ds_name in D_metrics_results and gt in D_metrics_results[ds_name] and D_metrics_results[ds_name][gt]:
                         all_D = []
                         for layer_idx, D in D_metrics_results[ds_name][gt].items():
                            all_D.append(D.flatten())
                         if all_D:
                            all_D = np.concatenate(all_D)
                            pos = (all_D > 0).mean() * 100
                            neg = (all_D < 0).mean() * 100

                    data_map[gt]['pos'].append(pos)
                    data_map[gt]['neg'].append(neg)

            x = np.arange(len(x_labels))
            width = 0.8 / (len(prat_types) * 2)

            for i, gt in enumerate(prat_types):
                offset_pos = (i*2 - len(prat_types)) * width + width/2
                offset_neg = (i*2+1 - len(prat_types)) * width + width/2

                ax.bar(x + offset_pos, data_map[gt]['pos'], width, label=f'{gt} Pos', color=prat_colors[gt], alpha=0.9)
                ax.bar(x + offset_neg, data_map[gt]['neg'], width, label=f'{gt} Neg', color=prat_colors[gt], alpha=0.4, hatch='//')

            ax.axhline(y=50, color='black', linestyle='--', linewidth=1, alpha=0.5)
            ax.set_xticks(x)
            ax.set_xticklabels(x_labels)
            ax.set_ylabel('Ratio (%)')
            ax.set_title(f'{ds_type} Datasets\nD Metric Pos/Neg Ratio')
            ax.legend(fontsize=8)
            ax.grid(axis='y', alpha=0.3)

        plt.tight_layout()
        plt.savefig('D_metric_ratio.png', dpi=150, bbox_inches='tight')
        plt.show()

    print("\nD metric plots saved:")
    print("  - D_metric_histogram.png")
    if len(prat_types) <= 2: print("  - D_metric_ratio.png")


# ============== Run ==============
def _load_yaml_config(path):
    """Load a YAML hyperparameter config and merge it into DATASET_CONFIGS."""
    import yaml
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"YAML config at {path} must be a top-level mapping")
    # Two layouts are supported:
    #   layout A (per-dataset):  {cornell: {...}, texas: {...}, ...}
    #   layout B (flat overrides applied to all datasets): {nhid: 128, lr: 1e-3}
    is_per_dataset = any(isinstance(v, dict) for v in cfg.values())
    if is_per_dataset:
        for ds_name, hp in cfg.items():
            if ds_name in DATASET_CONFIGS:
                DATASET_CONFIGS[ds_name].update(hp)
    else:
        for ds_name in DATASET_CONFIGS:
            DATASET_CONFIGS[ds_name].update(cfg)


def _apply_cli_overrides(args):
    """Apply non-None CLI hyperparameter flags to all DATASET_CONFIGS entries."""
    keys = ['nhid', 'nlayers', 'heads', 'drop_in', 'drop',
            'lr', 'weight_decay', 'epochs', 'patience']
    for k in keys:
        v = getattr(args, k, None)
        if v is not None:
            for ds_name in DATASET_CONFIGS:
                DATASET_CONFIGS[ds_name][k] = v


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(
        description='PRAT benchmark experiments on standard heterophilic / homophilic node-classification datasets.'
    )
    parser.add_argument('--datasets', nargs='+',
                        default=['cornell', 'texas', 'chameleon', 'squirrel', 'film',
                                 'cora', 'citeseer', 'pubmed'],
                        help='Datasets to run on. Default: all 8 standard benchmarks.')
    parser.add_argument('--models', nargs='+', default=['PRAT_sig'],
                        help="Models to evaluate. PRAT variants: 'PRAT_sig' (PRAT, signature init), "
                             "'PRAT_pos' (Lambda kept positive definite; alias 'PRAT_ones'), 'PRAT_fixed' "
                             "(Lambda frozen at the signature init). Baselines: 'GCN', 'SAGE', 'GIN', 'GAT', "
                             "'GATv2', 'ScaledDot', 'CPGNN', 'FAGCN', 'BernNet', 'GPR-GNN', 'H2GCN'.")
    parser.add_argument('--config-yaml', type=str, default=None,
                        help='Path to a YAML config that overrides DATASET_CONFIGS '
                             '(layout: per-dataset dict OR flat overrides applied to all).')
    parser.add_argument('--n-splits', type=int, default=10,
                        help='Number of random splits to average over.')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device: "cuda" or "cpu".')

    # Hyperparameter overrides (apply to every dataset if set)
    parser.add_argument('--nhid', type=int, default=None)
    parser.add_argument('--nlayers', type=int, default=None)
    parser.add_argument('--heads', type=int, default=None)
    parser.add_argument('--drop-in', type=float, default=None, dest='drop_in')
    parser.add_argument('--drop', type=float, default=None)
    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--weight-decay', type=float, default=None, dest='weight_decay')
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--patience', type=int, default=None)

    parser.add_argument('--quiet', action='store_true', help='Reduce per-epoch logging.')
    args = parser.parse_args()

    if args.config_yaml is not None:
        _load_yaml_config(args.config_yaml)
    _apply_cli_overrides(args)

    print(f"[exp] datasets={args.datasets}  models={args.models}  device={args.device}")
    print(f"[exp] effective DATASET_CONFIGS[{args.datasets[0]}] = {DATASET_CONFIGS[args.datasets[0]]}")

    results, params_info, D_metrics_results, model_names = run_experiment(
        model_list=args.models, verbose=not args.quiet,
    )
    print_results(results, params_info, model_names)
    print_D_metrics_summary(D_metrics_results, model_names)
    plot_results(results, params_info, model_names)
    plot_D_metrics(D_metrics_results, results, model_names)
