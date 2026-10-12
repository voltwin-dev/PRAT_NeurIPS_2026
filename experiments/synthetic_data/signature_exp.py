import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from torch_geometric.utils import to_undirected, coalesce, add_remaining_self_loops
import warnings
warnings.filterwarnings('ignore')
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

from utils.utils import *
from models.model import PRATModel, GATModel, GATv2Model
from experiments.synthetic_data.data_generation import (
    generate_synthetic_heterophilic_dataset_with_signature,
    compute_homophily
)


# Model name to class mapping for this experiment
MODEL_CLASSES = {
    'PRAT': PRATModel,
    'GATConv': GATModel,
    'GATv2Conv': GATv2Model,
}


def create_model(model_name, nfeat, nhid, nclass, nlayers, heads, drop_in, drop, init_type='signature', data=None):
    """
    Create model instance by name.

    Args:
        model_name: Model name string
        nfeat: Input feature dimension
        nhid: Hidden dimension
        nclass: Number of output classes
        nlayers: Number of layers
        heads: Number of attention heads
        drop_in: Input dropout rate
        drop: Hidden layer dropout rate
        init_type: Initialization type for PRAT ('signature', 'ones', 'index')
        data: PyG Data object (needed for PRAT)

    Returns:
        Model instance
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


# ============== Main Experiment ==============
def run_signature_experiment(fixed_homophily=0.15, verbose=True):
    set_seed(42)

    model_names = ['PRAT', 'GATConv', 'GATv2Conv']

    target_signatures = [
        (5, 0, 0),
        (4, 0, 1),
        (3, 0, 2),
        (2, 0, 3),
        (1, 0, 4)
    ]

    sig_labels = [f"{s[0]}p-{s[2]}n" for s in target_signatures]

    num_runs = 5

    data_config = {
        'n': 1000,
        'm': 1000,
        'num_classes': 5,
        'm1': 20,
        'm2': 25,
        'num_edges': 2000,
        'feature_noise_std': 0.4
    }

    model_config = {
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

    results = {m: {lbl: [] for lbl in sig_labels} for m in model_names}
    generated_info = {lbl: {'evals': [], 'homophily': []} for lbl in sig_labels}
    D_metric_results = {lbl: {} for lbl in sig_labels}

    print("="*80)
    print(f"GRAPH SIGNATURE EXPERIMENT (Fixed Homophily h={fixed_homophily})")
    print(f"Data: n={data_config['n']}, classes={data_config['num_classes']}")
    print("="*80)

    valid_signatures = []

    for s_idx, target_sig in enumerate(target_signatures):
        lbl = sig_labels[s_idx]
        print(f"\n--- Target Signature: {lbl} {target_sig} ---")

        try:
            data, _ = generate_synthetic_heterophilic_dataset_with_signature(
                n=data_config['n'],
                m=data_config['m'],
                num_classes=data_config['num_classes'],
                m1=data_config['m1'],
                m2=data_config['m2'],
                num_edges=data_config['num_edges'],
                homophily_ratio=fixed_homophily,
                target_signature=target_sig,
                feature_noise_std=data_config['feature_noise_std'],
                seed=42,
                max_matrix_attempts=2000
            )
            valid_signatures.append(lbl)

        except ValueError as e:
            print(f"Skipping {lbl}: {e}")
            for m in model_names:
                del results[m][lbl]
            del generated_info[lbl]
            del D_metric_results[lbl]
            continue

        actual_homophily = compute_homophily(data)
        _, eigenvalues, _ = compute_graph_signature_matrix(data)

        generated_info[lbl]['homophily'].append(actual_homophily)
        generated_info[lbl]['evals'].append(eigenvalues)

        print(f"  Generated! Actual h={actual_homophily:.3f}")
        print(f"  Eigenvalues: {eigenvalues[:]}")

        # Edge preprocessing
        edge_index = data.edge_index
        num_nodes = data.num_nodes
        edge_index = to_undirected(edge_index, num_nodes=num_nodes)
        edge_index = coalesce(edge_index, num_nodes=num_nodes)
        edge_index, _ = add_remaining_self_loops(edge_index, num_nodes=num_nodes)
        data.edge_index = edge_index

        nfeat = data.x.size(1)
        nclass = data.num_classes

        for run in range(num_runs):
            train_mask, val_mask, test_mask = create_random_split(
                data.num_nodes, seed=42 + run
            )
            data.train_mask = train_mask
            data.val_mask = val_mask
            data.test_mask = test_mask

            run_accs = {}

            for model_name in model_names:
                set_seed(42)

                model = create_model(
                    model_name, nfeat, model_config['nhid'], nclass, model_config['nlayers'],
                    model_config['heads'], model_config['drop_in'], model_config['drop'],
                    init_type=model_config['init_type'], data=data
                )

                if model_name == 'PRAT':
                    acc, trained_model = train_and_evaluate(model, data, model_config, return_model=True)

                    if run == 0:
                        D_metrics = extract_D_metrics(trained_model)
                        for layer_idx, D in D_metrics:
                            D_metric_results[lbl][layer_idx] = D
                else:
                    acc = train_and_evaluate(model, data, model_config, return_model=False)

                results[model_name][lbl].append(acc)
                run_accs[model_name] = acc

            if verbose:
                best_model = max(run_accs, key=run_accs.get)
                print(f"  Run {run}: Best {best_model} ({run_accs[best_model]*100:.1f}%)")

    return results, valid_signatures, generated_info, D_metric_results, model_config, fixed_homophily


def print_signature_results(results, valid_signatures):
    model_names = list(results.keys())

    print("\n" + "="*100)
    print("RESULTS TABLE: Accuracy vs Graph Signature")
    print("="*100)

    header = f"{'Signature':<15}"
    for m in model_names:
        header += f"{m:^15}"
    print(header)
    print("-"*100)

    for lbl in valid_signatures:
        row = f"{lbl:<15}"
        best_acc = 0
        best_model = ""

        for m in model_names:
            if lbl not in results[m]:
                row += "N/A".center(15)
                continue

            accs = results[m][lbl]
            if len(accs) == 0:
                row += "N/A".center(15)
                continue

            mean_acc = np.mean(accs) * 100
            std_acc = np.std(accs) * 100

            if mean_acc > best_acc:
                best_acc = mean_acc
                best_model = m

            row += f"{mean_acc:.2f}±{std_acc:.2f}".center(15)
        print(row + f"  Best: {best_model}")
    print("="*100)


def plot_signature_results(results, valid_signatures, generated_info, D_metric_results, model_config, fixed_h):
    model_names = list(results.keys())
    colors = ['#3498db', '#e74c3c', '#2ecc71', '#9b59b6', '#f1c40f', '#e67e22']

    if len(valid_signatures) == 0:
        print("No valid results to plot.")
        return

    # ================= 1. Accuracy Bar Chart =================
    fig, ax = plt.subplots(figsize=(14, 6))

    x = np.arange(len(valid_signatures))
    width = 0.12

    for i, m in enumerate(model_names):
        means = []
        stds = []
        for lbl in valid_signatures:
            if lbl in results[m] and len(results[m][lbl]) > 0:
                means.append(np.mean(results[m][lbl]) * 100)
                stds.append(np.std(results[m][lbl]) * 100)
            else:
                means.append(0)
                stds.append(0)

        offset = (i - len(model_names)/2) * width + width/2
        ax.bar(x + offset, means, width, yerr=stds, label=m,
               color=colors[i % len(colors)], capsize=3, alpha=0.9)

    ax.set_ylabel('Test Accuracy (%)', fontsize=12)
    ax.set_title(f'Performance by Graph Signature (Fixed Homophily h ≈ {fixed_h})', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(valid_signatures, fontsize=11)
    ax.set_xlabel('Signature Index (Pos-Neg Eigenvalues)', fontsize=12)
    ax.legend(loc='lower right')
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim(0, 100)

    plt.tight_layout()
    plt.savefig('signature_comparison_bar.png', dpi=150)
    plt.show()

    # ================= 2. Eigenvalue Spectrum Heatmap =================
    fig, ax = plt.subplots(figsize=(10, 5))

    eig_matrix = []
    for lbl in valid_signatures:
        if lbl in generated_info and generated_info[lbl]['evals']:
            eig_matrix.append(generated_info[lbl]['evals'][0])

    if eig_matrix:
        eig_matrix = np.array(eig_matrix).T

        im = ax.imshow(eig_matrix, cmap='RdBu_r', aspect='auto',
                      vmin=-np.abs(eig_matrix).max(), vmax=np.abs(eig_matrix).max())

        ax.set_xticks(np.arange(len(valid_signatures)))
        ax.set_xticklabels(valid_signatures)
        ax.set_xlabel('Target Signature', fontsize=12)
        ax.set_ylabel('Eigenvalues (Sorted)', fontsize=12)
        ax.set_title('Actual Eigenvalue Spectrum per Signature', fontsize=14)

        for i in range(eig_matrix.shape[0]):
            for j in range(eig_matrix.shape[1]):
                val = eig_matrix[i, j]
                color = "white" if abs(val) > 0.5 * np.abs(eig_matrix).max() else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontsize=8)

        plt.colorbar(im, ax=ax, label='Eigenvalue')

    plt.tight_layout()
    plt.savefig('signature_eigenvalue_spectrum.png', dpi=150)
    plt.show()

    # ================= 3. PRAT D Metric vs Signature =================
    fig, ax = plt.subplots(figsize=(10, 6))

    layer_idx = 0
    pos_ratios = []
    neg_ratios = []

    valid_indices = []

    for i, lbl in enumerate(valid_signatures):
        if lbl in D_metric_results and layer_idx in D_metric_results[lbl]:
            D = D_metric_results[lbl][layer_idx]
            pos_ratios.append((D > 0).mean() * 100)
            neg_ratios.append((D < 0).mean() * 100)
            valid_indices.append(i)

    if valid_indices:
        ax.plot(valid_indices, pos_ratios, 'o-', color='#e74c3c', label='Positive D %', linewidth=2)
        ax.plot(valid_indices, neg_ratios, 's-', color='#3498db', label='Negative D %', linewidth=2)

        ax.set_xticks(valid_indices)
        ax.set_xticklabels([valid_signatures[i] for i in valid_indices])
        ax.set_xlabel('Signature Index', fontsize=12)
        ax.set_ylabel('Ratio in D Metric (%)', fontsize=12)
        ax.set_title(f'PRAT Layer {layer_idx} Filter Signs vs Graph Signature', fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim(-5, 105)

    plt.tight_layout()
    plt.savefig('signature_PRAT_analysis.png', dpi=150)
    plt.show()

    print("\nPlots saved:")
    print(" - signature_comparison_bar.png")
    print(" - signature_eigenvalue_spectrum.png")
    print(" - signature_PRAT_analysis.png")


# ============== Run Experiment ==============
if __name__ == '__main__':
    FIXED_HOMOPHILY = 0.6

    results, valid_sigs, gen_info, D_metrics, config, fixed_h = run_signature_experiment(
        fixed_homophily=FIXED_HOMOPHILY,
        verbose=True
    )

    print_signature_results(results, valid_sigs)
    plot_signature_results(results, valid_sigs, gen_info, D_metrics, config, fixed_h)
