"""
Advanced Synthetic Data Experiment
===================================
Integrated experiment combining:
1. Homophily sweep (0.0 to 1.0 in 0.05 increments)
2. Custom signature-based data generation:
   - h=0.0: (1,0,4)
   - h=0.05~0.15: (2,0,3)
   - h=0.2~0.35: (3,0,2)
   - h=0.4~0.45: (4,0,1)
   - h=0.5~1.0: (5,0,0)
   - Data generation uses fixed seed=42
3. Model comparison: PRAT, GAT, GATv2
4. D-metric positive ratio analysis (Layer 0):
   - Averaged across all 5 splits
5. Attention heatmap visualization
6. Eigenvalue tracking across homophily levels

Outputs:
- CSV files with performance results
- CSV files with eigenvalue tracking
- Performance comparison graphs (PDF)
- Eigenvalue variation graphs (PDF)
- D-metric positive ratio graphs (PDF) with error bars
- Attention heatmaps for h=0.1 and h=0.9 (PDF)
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from torch_geometric.utils import add_remaining_self_loops, to_undirected, coalesce
from torch_geometric.data import Data
from typing import Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

from utils.utils import set_seed, train_and_evaluate, extract_D_metrics, create_random_split
from models.model import PRATModel, GATModel, GATv2Model
from models.prat import compute_graph_signature_eigenvalues
from experiments.synthetic_data.data_generation import (
    generate_synthetic_heterophilic_dataset_with_signature,
    compute_homophily
)


# ============== Configuration ==============
DATA_CONFIG = {
    'n': 1000,
    'm': 1000,
    'num_classes': 5,
    'm1': 20,
    'm2': 25,
    'num_edges': 2000,
    'feature_noise_std': 0.4
}

MODEL_CONFIG = {
    'nhid': 64,
    'nlayers': 2,
    'heads': 8,
    'drop_in': 0.6,
    'drop': 0.6,
    'lr': 0.002,
    'weight_decay': 5e-4,
    'epochs': 1000,
    'patience': 100,
    'init_type': 'signature'
}

# All possible signatures to try (ordered from most positive to most negative)
ALL_SIGNATURES = [
    (5, 0, 0),  # Most positive
    (4, 0, 1),
    (3, 0, 2),
    (2, 0, 3),
    (1, 0, 4),  # Most negative
]

# Models to compare (PRAT_sig, GAT, GATv2 with encoder/decoder)
MODEL_NAMES = ['PRAT', 'GATConv', 'GATv2Conv']
MODEL_CLASSES = {
    'PRAT': PRATModel,
    'GATConv': GATModel,
    'GATv2Conv': GATv2Model,
}
CONV_DISPLAY_NAMES = {'PRAT': 'PRAT', 'GATConv': 'GAT', 'GATv2Conv': 'GATv2'}

# Homophily levels
HOMOPHILY_LEVELS = np.arange(0.0, 1.05, 0.05).round(2).tolist()

NUM_RUNS = 5


def create_model(model_name, nfeat, nhid, nclass, nlayers, heads, drop_in, drop, init_type='signature', data=None):
    """
    Create model instance by name.
    """
    model_class = MODEL_CLASSES[model_name]

    kwargs = {
        'nfeat': nfeat,
        'nhid': nhid,
        'nclass': nclass,
        'nlayers': nlayers,
        'heads': heads,
        'drop_in': drop_in,
        'drop': drop,
    }

    # Add PRAT-specific parameters
    if model_class == PRATModel:
        kwargs['init_type'] = init_type
        kwargs['data'] = data

    return model_class(**kwargs)


def try_generate_with_adaptive_signature(
    homophily_ratio: float,
    mode: str = 'positive',
    seed: int = 42
) -> Tuple[Optional[Data], Optional[np.ndarray], Optional[Tuple[int, int, int]]]:
    """
    Try to generate data with the most positive or most negative signature available.

    Args:
        homophily_ratio: Target homophily
        mode: 'positive' for most positive signature, 'negative' for most negative
        seed: Random seed (fixed at 42)

    Returns:
        Tuple of (data, eigenvalues, achieved_signature) or (None, None, None) if all failed
    """
    if mode == 'positive':
        # Try from most positive to least positive
        signatures_to_try = ALL_SIGNATURES  # (5,0,0) first
    else:
        # Try from most negative to least negative
        signatures_to_try = ALL_SIGNATURES[::-1]  # (1,0,4) first

    for target_sig in signatures_to_try:
        try:
            set_seed(seed)
            data, eigenvalues = generate_synthetic_heterophilic_dataset_with_signature(
                n=DATA_CONFIG['n'],
                m=DATA_CONFIG['m'],
                num_classes=DATA_CONFIG['num_classes'],
                m1=DATA_CONFIG['m1'],
                m2=DATA_CONFIG['m2'],
                num_edges=DATA_CONFIG['num_edges'],
                homophily_ratio=homophily_ratio,
                target_signature=target_sig,
                feature_noise_std=DATA_CONFIG['feature_noise_std'],
                seed=seed,
                max_matrix_attempts=2000,
            )
            return data, eigenvalues, target_sig
        except ValueError:
            continue

    return None, None, None


def select_custom_signature_for_homophily(
    homophily_ratio: float,
    seed: int = 42
) -> Tuple[Optional[Data], Optional[np.ndarray], Optional[Tuple[int, int, int]]]:
    """
    Select signature based on homophily level:
    - h=0.0: (1,0,4)
    - h=0.05~0.15: (2,0,3)
    - h=0.2~0.35: (3,0,2)
    - h=0.4~0.45: (4,0,1)
    - h=0.5~1.0: (5,0,0)

    Args:
        homophily_ratio: Target homophily
        seed: Random seed (default: 42)

    Returns:
        Tuple of (data, eigenvalues, achieved_signature) or (None, None, None) if failed
    """
    # Determine target signature based on homophily level
    if homophily_ratio <= 0.0:
        target_sig = (1, 0, 4)
    elif homophily_ratio <= 0.15:
        target_sig = (2, 0, 3)
    elif homophily_ratio <= 0.35:
        target_sig = (3, 0, 2)
    elif homophily_ratio <= 0.45:
        target_sig = (4, 0, 1)
    else:  # h >= 0.5
        target_sig = (5, 0, 0)

    try:
        set_seed(seed)
        data, eigenvalues = generate_synthetic_heterophilic_dataset_with_signature(
            n=DATA_CONFIG['n'],
            m=DATA_CONFIG['m'],
            num_classes=DATA_CONFIG['num_classes'],
            m1=DATA_CONFIG['m1'],
            m2=DATA_CONFIG['m2'],
            num_edges=DATA_CONFIG['num_edges'],
            homophily_ratio=homophily_ratio,
            target_signature=target_sig,
            feature_noise_std=DATA_CONFIG['feature_noise_std'],
            seed=seed,
            max_matrix_attempts=2000,
            return_eigenvalues=True
        )
        return data, eigenvalues, target_sig
    except ValueError:
        return None, None, None


def preprocess_edges(data: Data) -> Data:
    """Preprocess edges: make undirected, add self-loops."""
    edge_index = data.edge_index
    num_nodes = data.num_nodes
    edge_index = to_undirected(edge_index, num_nodes=num_nodes)
    edge_index = coalesce(edge_index, num_nodes=num_nodes)
    edge_index, _ = add_remaining_self_loops(edge_index, num_nodes=num_nodes)
    data.edge_index = edge_index
    return data


# ============== 1. Model Performance Experiment ==============
def run_performance_experiment(verbose=True):
    """
    Run performance experiment across homophily levels with custom signature selection.

    Signature selection rules:
    - h=0.0: (1,0,4)
    - h=0.05~0.15: (2,0,3)
    - h=0.2~0.35: (3,0,2)
    - h=0.4~0.45: (4,0,1)
    - h=0.5~1.0: (5,0,0)

    Seeds:
    - Data generation: seed=42 (fixed)
    - Split generation: seed=42+run (varies per run)
    - Model training: seed=42 (fixed)
    """
    results = {m: {h: [] for h in HOMOPHILY_LEVELS} for m in MODEL_NAMES}
    D_metric_results = {h: {} for h in HOMOPHILY_LEVELS}
    eigenvalue_results = {}
    signature_used = {}
    actual_homophily = {}

    print("=" * 100)
    print("ADVANCED EXPERIMENT: Performance across Homophily with Custom Signature Selection")
    print(f"Models: {', '.join([CONV_DISPLAY_NAMES[m] for m in MODEL_NAMES])}")
    print("Signature rules: h=0.0→(1,0,4), h=0.05~0.15→(2,0,3), h=0.2~0.35→(3,0,2), h=0.4~0.45→(4,0,1), h≥0.5→(5,0,0)")
    print("=" * 100)

    for h in HOMOPHILY_LEVELS:
        print(f"\n{'='*80}")
        print(f"Homophily = {h:.2f}")
        print("=" * 80)

        # Data generation with fixed seed=42
        data, eigenvalues, achieved_sig = select_custom_signature_for_homophily(
            homophily_ratio=h,
            seed=42
        )

        if data is None:
            print(f"  FAILED: Could not generate data with custom signature")
            continue

        print(f"  Selected signature: {achieved_sig}")
        signature_used[h] = achieved_sig
        eigenvalue_results[h] = eigenvalues

        data = preprocess_edges(data)
        actual_h = compute_homophily(data)
        actual_homophily[h] = actual_h
        print(f"  Actual homophily: {actual_h:.3f}")
        print(f"  Eigenvalues: [{', '.join([f'{e:.4f}' for e in eigenvalues])}]")

        nfeat = data.x.size(1)
        nclass = data.num_classes

        for run in range(NUM_RUNS):
            # Split generation with seed=42+run
            train_mask, val_mask, test_mask = create_random_split(data.num_nodes, seed=42 + run)
            data.train_mask = train_mask
            data.val_mask = val_mask
            data.test_mask = test_mask

            for model_name in MODEL_NAMES:
                # Model training with seed=42
                set_seed(42)

                model = create_model(
                    model_name, nfeat, MODEL_CONFIG['nhid'], nclass, MODEL_CONFIG['nlayers'],
                    MODEL_CONFIG['heads'], MODEL_CONFIG['drop_in'], MODEL_CONFIG['drop'],
                    init_type=MODEL_CONFIG['init_type'], data=data
                )

                if model_name == 'PRAT':
                    acc, trained_model = train_and_evaluate(model, data, MODEL_CONFIG, verbose=False, return_model=True)

                    # Collect D-metrics for all runs
                    D_metrics = extract_D_metrics(trained_model)
                    for layer_idx, D in D_metrics:
                        if layer_idx not in D_metric_results[h]:
                            D_metric_results[h][layer_idx] = []
                        D_metric_results[h][layer_idx].append(D)
                else:
                    acc = train_and_evaluate(model, data, MODEL_CONFIG, verbose=False, return_model=False)

                results[model_name][h].append(acc)

        # Print run summary
        if verbose:
            print(f"  Results (mean±std):")
            for model_name in MODEL_NAMES:
                accs = results[model_name][h]
                if accs:
                    mean_acc = np.mean(accs) * 100
                    std_acc = np.std(accs) * 100
                    print(f"    {CONV_DISPLAY_NAMES[model_name]:8}: {mean_acc:.2f}±{std_acc:.2f}%")

    return results, D_metric_results, actual_homophily, eigenvalue_results, signature_used


def save_performance_csv(results, actual_homophily, signature_used, output_dir='.'):
    """Save performance results to CSV file."""
    rows = []
    for h in HOMOPHILY_LEVELS:
        row = {'homophily': h}

        if h in actual_homophily:
            row['actual_homophily'] = actual_homophily[h]
        else:
            row['actual_homophily'] = np.nan

        if h in signature_used:
            sig = signature_used[h]
            row['signature'] = f"{sig[0]}p-{sig[2]}n"
        else:
            row['signature'] = 'N/A'

        for model_name in MODEL_NAMES:
            accs = results[model_name][h]
            if accs:
                row[f'{CONV_DISPLAY_NAMES[model_name]}_mean'] = np.mean(accs) * 100
                row[f'{CONV_DISPLAY_NAMES[model_name]}_std'] = np.std(accs) * 100
            else:
                row[f'{CONV_DISPLAY_NAMES[model_name]}_mean'] = np.nan
                row[f'{CONV_DISPLAY_NAMES[model_name]}_std'] = np.nan
        rows.append(row)

    df = pd.DataFrame(rows)
    filename = os.path.join(output_dir, 'performance_custom_signature.csv')
    df.to_csv(filename, index=False)
    print(f"Saved: {filename}")


def save_eigenvalue_csv(eigenvalue_results, signature_used, output_dir='.'):
    """Save eigenvalue tracking results to CSV file."""
    rows = []
    for h in HOMOPHILY_LEVELS:
        row = {'homophily': h}

        if h in signature_used:
            sig = signature_used[h]
            row['signature'] = f"{sig[0]}p-{sig[2]}n"
        else:
            row['signature'] = 'N/A'

        if h in eigenvalue_results:
            eigs = eigenvalue_results[h]
            for i, e in enumerate(eigs):
                row[f'lambda_{i+1}'] = e
        else:
            for i in range(DATA_CONFIG['num_classes']):
                row[f'lambda_{i+1}'] = np.nan
        rows.append(row)

    df = pd.DataFrame(rows)
    filename = os.path.join(output_dir, 'eigenvalues_custom_signature.csv')
    df.to_csv(filename, index=False)
    print(f"Saved: {filename}")


def plot_performance_comparison(results, output_dir='.'):
    """Plot performance comparison graph."""
    colors = {'PRAT': '#3498db', 'GATConv': '#e74c3c', 'GATv2Conv': '#2ecc71'}
    markers = {'PRAT': 'o', 'GATConv': 's', 'GATv2Conv': '^'}

    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    for model_name in MODEL_NAMES:
        valid_h = []
        means = []
        stds = []

        for h in HOMOPHILY_LEVELS:
            accs = results[model_name][h]
            if accs:
                valid_h.append(h)
                means.append(np.mean(accs) * 100)
                stds.append(np.std(accs) * 100)

        if valid_h:
            ax.errorbar(valid_h, means, yerr=stds,
                       label=CONV_DISPLAY_NAMES[model_name],
                       color=colors[model_name],
                       marker=markers[model_name],
                       linewidth=2, markersize=6, capsize=3)

    ax.set_xlabel('Homophily', fontsize=12)
    ax.set_ylabel('Test Accuracy (%)', fontsize=12)
    ax.set_title('Model Performance with Custom Signature Selection', fontsize=14)
    ax.legend(fontsize=10, loc='best')
    ax.grid(alpha=0.3)
    ax.set_xlim(-0.05, 1.05)

    plt.tight_layout()
    filename = os.path.join(output_dir, 'fig_performance_comparison.pdf')
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {filename}")


def plot_eigenvalue_variation(eigenvalue_results, output_dir='.'):
    """Plot eigenvalue variation across homophily levels."""
    num_classes = DATA_CONFIG['num_classes']
    colors = plt.cm.viridis(np.linspace(0, 1, num_classes))

    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    for eig_idx in range(num_classes):
        valid_h = []
        eig_values = []

        for h in HOMOPHILY_LEVELS:
            if h in eigenvalue_results:
                eigs = eigenvalue_results[h]
                if len(eigs) > eig_idx:
                    valid_h.append(h)
                    eig_values.append(eigs[eig_idx])

        if valid_h:
            ax.plot(valid_h, eig_values, 'o-', color=colors[eig_idx],
                   label=f'λ_{eig_idx+1}', linewidth=2, markersize=6)

    ax.axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.7)
    ax.set_xlabel('Homophily', fontsize=12)
    ax.set_ylabel('Eigenvalue', fontsize=12)
    ax.set_title('Eigenvalue Variation with Custom Signature Selection', fontsize=14)
    ax.legend(fontsize=9, loc='best')
    ax.grid(alpha=0.3)
    ax.set_xlim(-0.05, 1.05)

    plt.tight_layout()
    filename = os.path.join(output_dir, 'fig_eigenvalue_variation.pdf')
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {filename}")


# ============== 2. D-Metric Positive Ratio Visualization (Layer 0 Only) ==============
def save_d_metric_csv(D_metric_results, output_dir='.'):
    """Save D-metric positive ratio results to CSV (Layer 0 only).

    Averages D-metrics across all splits (NUM_RUNS).
    """
    rows = []
    for h in HOMOPHILY_LEVELS:
        row = {'homophily': h}
        layer_idx = 0  # Layer 0 only
        if h in D_metric_results and layer_idx in D_metric_results[h]:
            D_list = D_metric_results[h][layer_idx]  # List of D-metrics from all runs
            if len(D_list) > 0:
                # Average positive/negative ratios across all runs
                pos_ratios = [(D > 0).mean() * 100 for D in D_list]
                neg_ratios = [(D < 0).mean() * 100 for D in D_list]
                means = [D.mean() for D in D_list]

                row['layer0_pos_ratio'] = np.mean(pos_ratios)
                row['layer0_pos_ratio_std'] = np.std(pos_ratios)
                row['layer0_neg_ratio'] = np.mean(neg_ratios)
                row['layer0_neg_ratio_std'] = np.std(neg_ratios)
                row['layer0_mean'] = np.mean(means)
                row['layer0_mean_std'] = np.std(means)
            else:
                row['layer0_pos_ratio'] = np.nan
                row['layer0_pos_ratio_std'] = np.nan
                row['layer0_neg_ratio'] = np.nan
                row['layer0_neg_ratio_std'] = np.nan
                row['layer0_mean'] = np.nan
                row['layer0_mean_std'] = np.nan
        else:
            row['layer0_pos_ratio'] = np.nan
            row['layer0_pos_ratio_std'] = np.nan
            row['layer0_neg_ratio'] = np.nan
            row['layer0_neg_ratio_std'] = np.nan
            row['layer0_mean'] = np.nan
            row['layer0_mean_std'] = np.nan
        rows.append(row)

    df = pd.DataFrame(rows)
    filename = os.path.join(output_dir, 'd_metric_custom_signature.csv')
    df.to_csv(filename, index=False)
    print(f"Saved: {filename}")


def plot_d_metric_positive_ratio(D_metric_results, output_dir='.'):
    """Plot D-metric positive ratio vs homophily (Layer 0 only).

    Averages D-metrics across all splits (NUM_RUNS) and shows error bars.
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    layer_idx = 0  # Layer 0 only

    valid_h = []
    pos_ratios_mean = []
    pos_ratios_std = []

    for h in HOMOPHILY_LEVELS:
        if h in D_metric_results and layer_idx in D_metric_results[h]:
            D_list = D_metric_results[h][layer_idx]  # List of D-metrics from all runs
            if len(D_list) > 0:
                # Calculate positive ratios for each run and then average
                pos_ratios = [(D > 0).mean() * 100 for D in D_list]
                valid_h.append(h)
                pos_ratios_mean.append(np.mean(pos_ratios))
                pos_ratios_std.append(np.std(pos_ratios))

    if valid_h:
        ax.errorbar(valid_h, pos_ratios_mean, yerr=pos_ratios_std,
                   marker='o',
                   color='#2ecc71',
                   linewidth=2.5, markersize=8,
                   capsize=3,
                   label='Layer 0',
                   markeredgecolor='black', markeredgewidth=0.5)

    ax.axhline(y=50, color='gray', linestyle='--', linewidth=1.5, alpha=0.7, label='50%')
    ax.set_xlabel('Homophily', fontsize=12)
    ax.set_ylabel('Positive Component Ratio (%)', fontsize=12)
    ax.set_title('D-Metric Positive Ratio with Custom Signature Selection', fontsize=14)
    ax.legend(fontsize=10, loc='best')
    ax.grid(alpha=0.3)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(0, 100)

    plt.tight_layout()
    filename = os.path.join(output_dir, 'fig_d_metric_positive_ratio.pdf')
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {filename}")


# ============== 3. Attention Heatmap Visualization ==============
def compute_label_pair_scores(attention_scores, edge_index, labels, num_classes, exclude_self_loops=True):
    """Compute mean attention score for each (source_label, target_label) pair."""
    scores = attention_scores.mean(dim=1).cpu().numpy()
    src = edge_index[0].cpu().numpy()
    dst = edge_index[1].cpu().numpy()
    labels_np = labels.cpu().numpy()

    score_sum = np.zeros((num_classes, num_classes))
    count_matrix = np.zeros((num_classes, num_classes))

    for i in range(len(src)):
        s, d = src[i], dst[i]
        if exclude_self_loops and s == d:
            continue
        src_label = labels_np[s]
        dst_label = labels_np[d]
        score_sum[src_label, dst_label] += scores[i]
        count_matrix[src_label, dst_label] += 1

    score_matrix = np.zeros_like(score_sum)
    mask = count_matrix > 0
    score_matrix[mask] = score_sum[mask] / count_matrix[mask]

    return score_matrix, count_matrix


def run_attention_experiment(homophily):
    """Run experiment and extract attention weights for PRAT and GAT with custom signature."""
    # Data generation with fixed seed=42
    data, eigenvalues, achieved_sig = select_custom_signature_for_homophily(
        homophily_ratio=homophily,
        seed=42
    )

    if data is None:
        print(f"  Skipped: Could not generate data for h={homophily}")
        return None

    print(f"  Using signature: {achieved_sig}")

    data = preprocess_edges(data)
    nfeat = data.x.size(1)
    nclass = data.num_classes

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data_device = data.to(device)

    model_results = {}

    for model_name in ['PRAT', 'GATConv']:
        set_seed(42)

        model = create_model(
            model_name, nfeat, MODEL_CONFIG['nhid'], nclass, MODEL_CONFIG['nlayers'],
            MODEL_CONFIG['heads'], MODEL_CONFIG['drop_in'], MODEL_CONFIG['drop'],
            init_type=MODEL_CONFIG['init_type'] if model_name == 'PRAT' else 'ones',
            data=data
        )

        acc, trained_model = train_and_evaluate(model, data, MODEL_CONFIG, verbose=False, return_model=True)

        trained_model = trained_model.to(device)
        trained_model.eval()

        with torch.no_grad():
            _, attention_weights_list = trained_model(data_device, return_attention=True)

        if not attention_weights_list:
            continue

        layer_score_matrices = []
        for layer_idx, (alpha, edge_idx) in enumerate(attention_weights_list):
            score_matrix, count_matrix = compute_label_pair_scores(
                alpha, edge_idx, data.y, nclass, exclude_self_loops=False
            )
            layer_score_matrices.append({
                'score_matrix': score_matrix,
                'count_matrix': count_matrix
            })

        model_results[model_name] = {
            'layer_score_matrices': layer_score_matrices,
            'accuracy': acc
        }

    return {
        'model_results': model_results,
        'nclass': nclass,
        'homophily': homophily,
        'signature': achieved_sig
    }


def plot_attention_heatmap(result, layer_idx, output_filename, cmap='viridis', vmax=1.0):
    """Generate 1x2 grid comparing attention scores of PRAT and GAT."""
    if result is None:
        return

    model_results = result['model_results']
    nclass = result['nclass']
    homophily = result['homophily']

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for idx, (model_name, display_name) in enumerate([('PRAT', 'PRAT'), ('GATConv', 'GAT')]):
        ax = axes[idx]

        if model_name not in model_results:
            ax.text(0.5, 0.5, 'N/A', ha='center', va='center', fontsize=14)
            continue

        model_result = model_results[model_name]

        if layer_idx >= len(model_result['layer_score_matrices']):
            continue

        layer_data = model_result['layer_score_matrices'][layer_idx]
        score_matrix = layer_data['score_matrix']
        count_matrix = layer_data['count_matrix']

        mask = count_matrix == 0

        sns.heatmap(score_matrix,
                    ax=ax,
                    cmap=cmap,
                    vmin=0,
                    vmax=vmax,
                    annot=True,
                    fmt='.2f',
                    cbar=True,
                    square=True,
                    linewidths=0.5,
                    linecolor='lightgray',
                    mask=mask,
                    annot_kws={'fontsize': 8})

        ax.set_title(f'{display_name}', fontsize=14, fontweight='bold')
        ax.set_xlabel('Target Class', fontsize=11)
        ax.set_ylabel('Source Class', fontsize=11)

        for i in range(nclass):
            for j in range(nclass):
                if count_matrix[i, j] == 0:
                    ax.text(j + 0.5, i + 0.5, 'N/A',
                           ha='center', va='center',
                           fontsize=8, color='gray', fontweight='bold')

    plt.tight_layout()
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_filename}")


def run_attention_visualization(output_dir='.'):
    """Generate attention heatmaps for h=0.1 and h=0.9 with custom signature."""
    homophily_levels = [0.1, 0.9]

    print("\n" + "=" * 80)
    print("ATTENTION VISUALIZATION")
    print("=" * 80)

    for h in homophily_levels:
        print(f"\nGenerating heatmaps for h={h}...")

        result = run_attention_experiment(h)

        if result is None:
            continue

        # Layer 0 only
        h_str = f'{int(h*10):02d}'
        filename = os.path.join(output_dir, f'fig_attention_h{h_str}_custom.pdf')
        plot_attention_heatmap(result, layer_idx=0, output_filename=filename)


# ============== Main ==============
def main():
    # Create output directory
    output_dir = os.path.dirname(os.path.abspath(__file__))

    print("=" * 100)
    print("ADVANCED SYNTHETIC DATA EXPERIMENT")
    print("=" * 100)
    print(f"Output directory: {output_dir}")
    print()

    # 1. Run performance experiment
    print("\n" + "=" * 100)
    print("PART 1: Model Performance Comparison with Custom Signature Selection")
    print("=" * 100)
    results, D_metric_results, actual_homophily, eigenvalue_results, signature_used = run_performance_experiment(verbose=True)

    # Save CSV and plot
    save_performance_csv(results, actual_homophily, signature_used, output_dir)
    save_eigenvalue_csv(eigenvalue_results, signature_used, output_dir)
    plot_performance_comparison(results, output_dir)
    plot_eigenvalue_variation(eigenvalue_results, output_dir)

    # 2. D-metric analysis (Layer 0 only)
    print("\n" + "=" * 100)
    print("PART 2: D-Metric Positive Ratio Analysis (Layer 0)")
    print("=" * 100)
    save_d_metric_csv(D_metric_results, output_dir)
    plot_d_metric_positive_ratio(D_metric_results, output_dir)

    # 3. Attention visualization
    print("\n" + "=" * 100)
    print("PART 3: Attention Heatmap Visualization")
    print("=" * 100)
    run_attention_visualization(output_dir)

    # Summary
    print("\n" + "=" * 100)
    print("EXPERIMENT COMPLETE")
    print("=" * 100)
    print("\nGenerated files:")
    print("  Performance:")
    print("    - performance_custom_signature.csv")
    print("    - fig_performance_comparison.pdf")
    print("  Eigenvalues:")
    print("    - eigenvalues_custom_signature.csv")
    print("    - fig_eigenvalue_variation.pdf")
    print("  D-Metric (Layer 0):")
    print("    - d_metric_custom_signature.csv")
    print("    - fig_d_metric_positive_ratio.pdf")
    print("  Attention Heatmaps (Layer 0):")
    print("    - fig_attention_h01_custom.pdf")
    print("    - fig_attention_h09_custom.pdf")
    print("=" * 100)


if __name__ == '__main__':
    main()
