import sys
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import optuna
from optuna.trial import TrialState
import json
import pickle
import argparse
from datetime import datetime
from torch_geometric.utils import add_remaining_self_loops, to_undirected, coalesce
from torch_geometric.datasets import Planetoid, WikipediaNetwork, WebKB, Actor, HeterophilousGraphDataset
import warnings
warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)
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


# ============== Data Loading ==============
def get_data(name, split=0):
    path = './data/' + name

    # Platonov et al. (2023) filtered datasets (duplicate-free)
    FILTERED_DATASETS = ['chameleon-filtered', 'squirrel-filtered']

    if name in FILTERED_DATASETS:
        raw_name = name.replace('-filtered', '_filtered')
        npz_path = os.path.join(path, f'{raw_name}.npz')
        # Download if not cached
        if not os.path.exists(npz_path):
            os.makedirs(path, exist_ok=True)
            url = f'https://github.com/yandex-research/heterophilous-graphs/raw/main/data/{raw_name}.npz'
            import urllib.request
            urllib.request.urlretrieve(url, npz_path)
        d = np.load(npz_path)
        from torch_geometric.data import Data
        edge_index = torch.tensor(d['edges'], dtype=torch.long).t().contiguous()
        data = Data(
            x=torch.tensor(d['node_features'], dtype=torch.float),
            y=torch.tensor(d['node_labels'], dtype=torch.long),
            edge_index=edge_index,
        )
        data = preprocess_graph(data)
        # 10 pre-defined splits — shape may be (num_splits, N) or (N, num_splits)
        train_masks = d['train_masks']
        if train_masks.shape[0] < train_masks.shape[1]:
            train_masks = train_masks.T  # (N, num_splits)
            val_masks = d['val_masks'].T
            test_masks = d['test_masks'].T
        else:
            val_masks = d['val_masks']
            test_masks = d['test_masks']
        s = split % train_masks.shape[1]
        data.train_mask = torch.tensor(train_masks[:, s], dtype=torch.bool)
        data.val_mask = torch.tensor(val_masks[:, s], dtype=torch.bool)
        data.test_mask = torch.tensor(test_masks[:, s], dtype=torch.bool)
        return data

    # Platonov et al. (2023) heterophilous graph datasets (PyG built-in)
    PLATONOV_MAP = {
        'roman-empire': 'Roman-empire',
        'amazon-ratings': 'Amazon-ratings',
        'minesweeper': 'Minesweeper',
        'tolokers': 'Tolokers',
        'questions': 'Questions',
    }

    if name in PLATONOV_MAP:
        dataset = HeterophilousGraphDataset(root=path, name=PLATONOV_MAP[name])
        data = dataset[0]
        data = preprocess_graph(data)
        # These datasets provide 10 pre-defined splits as (N, 10) masks
        if data.train_mask.dim() == 2:
            s = split % data.train_mask.size(1)
            data.train_mask = data.train_mask[:, s]
            data.val_mask = data.val_mask[:, s]
            data.test_mask = data.test_mask[:, s]
        return data

    if name in ['cora', 'citeseer', 'pubmed']:
        dataset = Planetoid(root=path, name=name)
    elif name in ['chameleon', 'squirrel']:
        dataset = WikipediaNetwork(root=path, name=name)
    elif name in ['cornell', 'texas', 'wisconsin']:
        dataset = WebKB(root=path, name=name)
    elif name == 'film':
        dataset = Actor(root=path)

    data = dataset[0]
    data = preprocess_graph(data)

    if name in ['cora', 'citeseer', 'pubmed']:
        return data

    if name in ['chameleon', 'squirrel']:
        splits_file = np.load(f'{path}/{name}/geom_gcn/raw/{name}_split_0.6_0.2_{split}.npz')
    elif name in ['cornell', 'texas', 'wisconsin']:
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
        model_name: Model name string (e.g., 'PRAT_sig', 'PRAT_ones', 'GATConv')

    Returns:
        tuple: (model_class, extra_kwargs)
    """
    if model_name == 'PRAT_sig':
        return PRATModel, {'init_type': 'signature'}
    elif model_name == 'PRAT_ones':
        return PRATModel, {'init_type': 'ones'}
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
    elif model_name == 'SAGE':
        return SAGEModel, {}
    elif model_name == 'GIN':
        return GINModel, {}
    elif model_name == 'CPGNN':
        return CPGNNModel, {}
    elif model_name == 'ACMGCN':
        return ACMGCNModel, {'use_identity': True}
    elif model_name == 'FAGCN':
        return FAGCNModel, {'eps': 0.0}
    elif model_name == 'GCNII':
        return GCNIIModel, {'lamda': 0.5, 'alpha': 0.1, 'variant': False}
    elif model_name == 'M2MGNN':
        return M2MGNNModel, {'c': 4, 'beta': 0.5, 'temperature': 1.0}
    elif model_name == 'G2GNN':
        return G2GNNModel, {'conv_type': 'GAT', 'p': 2., 'use_gg_conv': True}
    elif model_name == 'BernNet':
        return BernNetModel, {'K': 10}
    elif model_name == 'GPRGNN':
        return GPRGNNModel, {'K': 10, 'alpha': 0.1, 'Init': 'PPR'}
    elif model_name == 'APPNP':
        return APPNPModel, {'K': 10, 'alpha': 0.1}
    elif model_name == 'LRGNN':
        return LRGNNModel, {'k': 10, 'gamma': 1, 'alpha': 0.9, 'beta': 0.5,
                           'eps': 0.1, 'lamda': 0.5, 'delta': 0.9, 'r': 0.5,
                           'init_v': 'mlp', 'predictor_type': 'mlp'}
    elif model_name == 'CMGNN':
        return CMGNNModel, {'structure_info': False, 'lambda_': 0.5, 'variant': False}
    elif model_name == 'H2GCN':
        return H2GCNModel, {'k': 2, 'use_relu': True}
    elif model_name == 'GGCN':
        return GGCNModel, {'use_degree': True, 'use_sign': True, 'use_decay': True,
                          'exponent': 3.0, 'scale_init': 0.5, 'deg_intercept_init': 0.5}
    elif model_name == 'GBKGNN':
        return GBKGNNModel, {'dim_size': 16, 'lamda': 0.0}
    elif model_name == 'GloGNN':
        return GloGNNModel, {'alpha': 0.5, 'beta': 1.0, 'gamma': 0.5, 'delta': 0.5,
                            'norm_layers': 1, 'orders': 2, 'norm_func_id': 2, 'orders_func_id': 2}
    elif model_name == 'HAT':
        return HATModel, {'curvature': 1.0, 'trainable_curvature': True}
    elif model_name == 'AEROGNN':
        return AEROGNNModel, {'lambd': 1.0, 'add_dropout': False, 'mlp_layers': 1}
    elif model_name == 'OrderedGNN':
        return OrderedGNNModel, {'add_self_loops': False, 'simple_gating': False,
                                'tm': True, 'diff_or': True, 'chunk_size': 16}
    elif model_name == 'N2':
        return N2Model, {'n_q': 8, 'n_pnode': 256, 'self_loop': True}
    else:
        raise ValueError(f"Unknown model: {model_name}")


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
    if model_class in [PRATModel, CPGNNModel, LRGNNModel, GloGNNModel, AEROGNNModel]:
        kwargs['data'] = data

    # Add extra kwargs
    kwargs.update(extra_kwargs)

    return model_class(**kwargs)


# ============== Hyperparameter Search Space ==============
SEARCH_SPACE = {
    'nhid': [64],
    'nlayers': [1, 2, 3, 4],
    'heads': [1, 2, 4, 8, 16],
    'drop_in': (0.0, 0.9),      # continuous
    'drop': (0.0, 0.9),          # continuous
    'lr': (1e-4, 1e-1),          # log scale
    'weight_decay': (1e-5, 1e-2) # log scale
}

# Fixed training params
FIXED_PARAMS = {
    'epochs': 1000,
    'patience': 100
}


# ============== Optuna Objective ==============
def create_objective(model_name, dataset_name, n_splits=10, val_splits=3):
    """
    Optuna objective function factory

    Args:
        model_name: Model name string
        dataset_name: Dataset name
        n_splits: Number of splits for final evaluation
        val_splits: Number of splits used during optimization (for speed)
    """

    def objective(trial):
        # Sample hyperparameters
        nhid = trial.suggest_categorical('nhid', SEARCH_SPACE['nhid'])
        nlayers = trial.suggest_categorical('nlayers', SEARCH_SPACE['nlayers'])
        heads = trial.suggest_categorical('heads', SEARCH_SPACE['heads'])
        drop_in = trial.suggest_float('drop_in', *SEARCH_SPACE['drop_in'])
        drop = trial.suggest_float('drop', *SEARCH_SPACE['drop'])
        lr = trial.suggest_float('lr', *SEARCH_SPACE['lr'], log=True)
        weight_decay = trial.suggest_float('weight_decay', *SEARCH_SPACE['weight_decay'], log=True)

        config = {
            'nhid': nhid,
            'nlayers': nlayers,
            'heads': heads,
            'drop_in': drop_in,
            'drop': drop,
            'lr': lr,
            'weight_decay': weight_decay,
            'epochs': FIXED_PARAMS['epochs'],
            'patience': FIXED_PARAMS['patience']
        }

        val_accs = []

        # Evaluate on subset of splits for speed during optimization
        if dataset_name in ['cora', 'citeseer', 'pubmed']:
            # Homophilic: use random splits
            data = get_data(dataset_name)
            nfeat = data.x.size(1)
            nclass = data.y.max().item() + 1

            for split_idx in range(val_splits):

                train_mask, val_mask, test_mask = create_random_split(
                    data.num_nodes, seed=42 + split_idx
                )
                data.train_mask = train_mask
                data.val_mask = val_mask
                data.test_mask = test_mask

                set_seed(42)

                model = create_model(
                    model_name, nfeat, config['nhid'], nclass, config['nlayers'],
                    config['heads'], config['drop_in'], config['drop'], data=data
                )

                acc = train_and_evaluate(model, data, config, verbose=False)
                val_accs.append(acc)

                # Pruning: report intermediate value
                trial.report(np.mean(val_accs), split_idx)
                if trial.should_prune():
                    raise optuna.TrialPruned()
        else:
            # Heterophilic: use predefined splits
            for split_idx in range(val_splits):
                set_seed(42)

                data = get_data(dataset_name, split=split_idx)
                nfeat = data.x.size(1)
                nclass = data.y.max().item() + 1

                model = create_model(
                    model_name, nfeat, config['nhid'], nclass, config['nlayers'],
                    config['heads'], config['drop_in'], config['drop'], data=data
                )

                acc = train_and_evaluate(model, data, config, verbose=False)
                val_accs.append(acc)

                # Pruning
                trial.report(np.mean(val_accs), split_idx)
                if trial.should_prune():
                    raise optuna.TrialPruned()

        return np.mean(val_accs)

    return objective


# ============== Full Evaluation with Best Params ==============
def evaluate_with_best_params(model_name, dataset_name, best_params, n_splits=10):
    """Evaluate the best hyperparameters across all splits."""

    config = {
        **best_params,
        'epochs': FIXED_PARAMS['epochs'],
        'patience': FIXED_PARAMS['patience']
    }

    test_accs = []

    if dataset_name in ['cora', 'citeseer', 'pubmed']:
        data = get_data(dataset_name)
        nfeat = data.x.size(1)
        nclass = data.y.max().item() + 1

        for split_idx in range(n_splits):

            train_mask, val_mask, test_mask = create_random_split(
                data.num_nodes, seed=42 + split_idx
            )
            data.train_mask = train_mask
            data.val_mask = val_mask
            data.test_mask = test_mask

            set_seed(42)

            model = create_model(
                model_name, nfeat, config['nhid'], nclass, config['nlayers'],
                config['heads'], config['drop_in'], config['drop'], data=data
            )

            acc = train_and_evaluate(model, data, config, verbose=False)
            test_accs.append(acc)
    else:
        for split_idx in range(n_splits):
            set_seed(42)

            data = get_data(dataset_name, split=split_idx)
            nfeat = data.x.size(1)
            nclass = data.y.max().item() + 1

            model = create_model(
                model_name, nfeat, config['nhid'], nclass, config['nlayers'],
                config['heads'], config['drop_in'], config['drop'], data=data
            )

            acc = train_and_evaluate(model, data, config, verbose=False)
            test_accs.append(acc)

    return test_accs


# ============== Dataset Constants ==============
DATASETS_HETERO = ['cornell', 'texas', 'chameleon', 'squirrel', 'film']
DATASETS_HOMO = ['cora', 'citeseer', 'pubmed']
DATASETS_PLATONOV = ['chameleon-filtered', 'squirrel-filtered']
ALL_DATASETS = DATASETS_HETERO + DATASETS_HOMO + DATASETS_PLATONOV


# ============== Main Optimization ==============
def run_hyperparameter_optimization(
    model_list=None,
    dataset_list=None,
    n_trials=50,
    val_splits=3,
    n_eval_splits=10,
    timeout=None,
    save_prefix='hpopt'
):
    """
    Hyperparameter optimization using Optuna.

    Args:
        model_list: list of models (None falls back to defaults).
        dataset_list: list of datasets (None means all).
        n_trials: number of Optuna trials.
        val_splits: number of splits used during optimization (kept small for speed).
        n_eval_splits: number of splits for the final evaluation.
        timeout: per-trial timeout (seconds).
        save_prefix: prefix for saved files.
    """

    # Default models
    default_models = ['PRAT_sig', 'PRAT_ones', 'GATConv', 'GATv2Conv', 'GCN']
    model_names = model_list if model_list is not None else default_models

    # Default datasets (all)
    all_datasets = dataset_list if dataset_list is not None else ALL_DATASETS

    # Results storage
    all_results = {
        'best_params': {},      # best_params[model][dataset] = params_dict
        'optimization_history': {},  # study history
        'final_results': {},    # final_results[model][dataset] = {'mean': x, 'std': y, 'accs': [...]}
        'metadata': {
            'n_trials': n_trials,
            'val_splits': val_splits,
            'n_eval_splits': n_eval_splits,
            'search_space': SEARCH_SPACE,
            'timestamp': datetime.now().strftime('%Y%m%d_%H%M%S')
        }
    }

    print("=" * 100)
    print(f"HYPERPARAMETER OPTIMIZATION with Optuna")
    print(f"Models: {model_names}")
    print(f"Datasets: {all_datasets}")
    print(f"Trials per (model, dataset): {n_trials}")
    print(f"Validation splits: {val_splits}, Evaluation splits: {n_eval_splits}")
    print("=" * 100)

    for model_name in model_names:
        all_results['best_params'][model_name] = {}
        all_results['optimization_history'][model_name] = {}
        all_results['final_results'][model_name] = {}

        print(f"\n{'#'*80}")
        print(f"# Model: {model_name}")
        print(f"{'#'*80}")

        for dataset_name in all_datasets:
            print(f"\n{'='*60}")
            print(f"Optimizing {model_name} on {dataset_name.upper()}")
            print(f"{'='*60}")

            # Create Optuna study
            study = optuna.create_study(
                direction='maximize',
                sampler=optuna.samplers.TPESampler(seed=42),
                pruner=optuna.pruners.MedianPruner(n_warmup_steps=1)
            )

            # Optimize
            objective = create_objective(
                model_name, dataset_name,
                n_splits=n_eval_splits,
                val_splits=val_splits
            )

            study.optimize(
                objective,
                n_trials=n_trials,
                timeout=timeout,
                show_progress_bar=True
            )

            # Get best params
            best_params = study.best_params
            best_value = study.best_value

            print(f"\nBest trial:")
            print(f"  Value (val acc): {best_value * 100:.2f}%")
            print(f"  Params:")
            for key, value in best_params.items():
                if isinstance(value, float):
                    print(f"    {key}: {value:.6f}")
                else:
                    print(f"    {key}: {value}")

            # Store optimization history
            all_results['best_params'][model_name][dataset_name] = best_params
            all_results['optimization_history'][model_name][dataset_name] = {
                'best_value': best_value,
                'n_trials': len(study.trials),
                'n_complete': len([t for t in study.trials if t.state == TrialState.COMPLETE]),
                'n_pruned': len([t for t in study.trials if t.state == TrialState.PRUNED])
            }

            # Final evaluation with best params
            print(f"\nEvaluating with best params on {n_eval_splits} splits...")
            test_accs = evaluate_with_best_params(
                model_name, dataset_name, best_params, n_splits=n_eval_splits
            )

            mean_acc = np.mean(test_accs) * 100
            std_acc = np.std(test_accs) * 100

            print(f"Final Test Accuracy: {mean_acc:.2f} ± {std_acc:.2f}%")

            all_results['final_results'][model_name][dataset_name] = {
                'mean': mean_acc,
                'std': std_acc,
                'accs': test_accs
            }

    # Save results
    timestamp = all_results['metadata']['timestamp']

    # Save as JSON (readable)
    json_path = f'{save_prefix}_results_{timestamp}.json'
    with open(json_path, 'w') as f:
        # Convert numpy arrays to lists for JSON serialization
        json_results = {
            'best_params': all_results['best_params'],
            'optimization_history': all_results['optimization_history'],
            'final_results': {
                model: {
                    ds: {
                        'mean': res['mean'],
                        'std': res['std'],
                        'accs': [float(a) for a in res['accs']]
                    }
                    for ds, res in datasets.items()
                }
                for model, datasets in all_results['final_results'].items()
            },
            'metadata': all_results['metadata']
        }
        json.dump(json_results, f, indent=2)
    print(f"\nResults saved to: {json_path}")

    # Save as pickle (full objects)
    pkl_path = f'{save_prefix}_results_{timestamp}.pkl'
    with open(pkl_path, 'wb') as f:
        pickle.dump(all_results, f)
    print(f"Results saved to: {pkl_path}")

    return all_results


# ============== Print Summary ==============
def print_optimization_summary(all_results):
    """Print a summary of the optimization results."""

    print("\n" + "=" * 120)
    print("HYPERPARAMETER OPTIMIZATION SUMMARY")
    print("=" * 120)

    model_names = list(all_results['final_results'].keys())
    # Get datasets from results
    first_model = model_names[0]
    all_datasets = list(all_results['final_results'][first_model].keys())
    datasets_hetero = [d for d in all_datasets if d in DATASETS_HETERO]
    datasets_homo = [d for d in all_datasets if d in DATASETS_HOMO]

    # Table header
    col_width = max(18, 100 // len(model_names))
    header = f"{'Dataset':<12}"
    for m in model_names:
        header += f"{m:^{col_width}}"
    print(header)
    print("-" * 120)

    # Heterophilic
    print("[ Heterophilic ]")
    for ds_name in datasets_hetero:
        row = f"{ds_name:<12}"
        best_acc = 0
        best_model = ""

        for m in model_names:
            res = all_results['final_results'][m][ds_name]
            mean_acc = res['mean']
            std_acc = res['std']

            if mean_acc > best_acc:
                best_acc = mean_acc
                best_model = m

            row += f"{mean_acc:.2f}±{std_acc:.2f}".center(col_width)

        print(row + f"  Best: {best_model}")

    # Homophilic
    print("-" * 120)
    print("[ Homophilic ]")
    for ds_name in datasets_homo:
        row = f"{ds_name:<12}"
        best_acc = 0
        best_model = ""

        for m in model_names:
            res = all_results['final_results'][m][ds_name]
            mean_acc = res['mean']
            std_acc = res['std']

            if mean_acc > best_acc:
                best_acc = mean_acc
                best_model = m

            row += f"{mean_acc:.2f}±{std_acc:.2f}".center(col_width)

        print(row + f"  Best: {best_model}")

    print("=" * 120)

    # Best params for each model-dataset pair
    print("\n" + "=" * 120)
    print("BEST HYPERPARAMETERS")
    print("=" * 120)

    for m in model_names:
        print(f"\n{'='*60}")
        print(f"Model: {m}")
        print(f"{'='*60}")

        for ds_name in all_datasets:
            params = all_results['best_params'][m][ds_name]
            res = all_results['final_results'][m][ds_name]

            print(f"\n  {ds_name}: {res['mean']:.2f}±{res['std']:.2f}%")
            print(f"    nhid={params['nhid']}, nlayers={params['nlayers']}, heads={params['heads']}")
            print(f"    drop_in={params['drop_in']:.3f}, drop={params['drop']:.3f}")
            print(f"    lr={params['lr']:.6f}, weight_decay={params['weight_decay']:.6f}")

    # Win count
    print("\n" + "=" * 80)
    print("WIN COUNT")
    print("=" * 80)

    win_count = {m: 0 for m in model_names}

    for ds_name in all_datasets:
        best_acc = 0
        best_model = ""
        for m in model_names:
            mean_acc = all_results['final_results'][m][ds_name]['mean']
            if mean_acc > best_acc:
                best_acc = mean_acc
                best_model = m
        win_count[best_model] += 1

    for model_name, count in sorted(win_count.items(), key=lambda x: -x[1]):
        bar = "█" * count
        print(f"  {model_name:18}: {count} wins {bar}")


# ============== Generate Config File ==============
def generate_best_configs(all_results, output_path='best_configs.py'):
    """Save the optimized hyperparameters to a config file."""

    model_names = list(all_results['best_params'].keys())
    all_datasets = list(all_results['best_params'][model_names[0]].keys())

    lines = [
        "# Auto-generated best hyperparameters from Optuna optimization",
        f"# Generated at: {all_results['metadata']['timestamp']}",
        "",
        "OPTIMIZED_CONFIGS = {"
    ]

    for m in model_names:
        lines.append(f"    '{m}': {{")

        for ds_name in all_datasets:
            params = all_results['best_params'][m][ds_name]
            res = all_results['final_results'][m][ds_name]

            lines.append(f"        '{ds_name}': {{")
            lines.append(f"            'nhid': {params['nhid']},")
            lines.append(f"            'nlayers': {params['nlayers']},")
            lines.append(f"            'heads': {params['heads']},")
            lines.append(f"            'drop_in': {params['drop_in']:.4f},")
            lines.append(f"            'drop': {params['drop']:.4f},")
            lines.append(f"            'lr': {params['lr']:.6f},")
            lines.append(f"            'weight_decay': {params['weight_decay']:.6f},")
            lines.append(f"            'epochs': 1000,")
            lines.append(f"            'patience': 100,")
            lines.append(f"            # Result: {res['mean']:.2f}±{res['std']:.2f}%")
            lines.append(f"        }},")

        lines.append(f"    }},")

    lines.append("}")

    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))

    print(f"\nBest configs saved to: {output_path}")


# ============== Generate CSV File ==============
def generate_results_csv(all_results, output_path='results.csv'):
    """Save the optimization results to a CSV file."""
    import csv

    model_names = list(all_results['best_params'].keys())
    all_datasets = list(all_results['best_params'][model_names[0]].keys())

    # CSV header
    fieldnames = [
        'model', 'dataset', 'mean_acc', 'std_acc',
        'nhid', 'nlayers', 'heads', 'drop_in', 'drop', 'lr', 'weight_decay'
    ]

    rows = []
    for m in model_names:
        for ds_name in all_datasets:
            params = all_results['best_params'][m][ds_name]
            res = all_results['final_results'][m][ds_name]

            rows.append({
                'model': m,
                'dataset': ds_name,
                'mean_acc': f"{res['mean']:.2f}",
                'std_acc': f"{res['std']:.2f}",
                'nhid': params['nhid'],
                'nlayers': params['nlayers'],
                'heads': params['heads'],
                'drop_in': f"{params['drop_in']:.4f}",
                'drop': f"{params['drop']:.4f}",
                'lr': f"{params['lr']:.6f}",
                'weight_decay': f"{params['weight_decay']:.6f}"
            })

    with open(output_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Results CSV saved to: {output_path}")


# ============== Run ==============
if __name__ == '__main__':
    # Available models
    AVAILABLE_MODELS = [
        'PRAT_sig',      # PRAT with signature initialization
        'PRAT_ones',     # PRAT with ones initialization
        'GATConv',       # Graph Attention Network (original)
        'GATv2Conv',     # Graph Attention Network v2
        'GCN',           # Graph Convolutional Network
        'SAGE',          # GraphSAGE
        'GIN',           # Graph Isomorphism Network
        'ScaledDot',     # Scaled Dot-Product Attention
        'CPGNN',         # Compatibility-based GNN
        'ACMGCN',        # Adaptive Channel Mixing GCN (use_identity via model arg)
        'FAGCN',         # Frequency Adaptive GCN (eps=0.2 by default)
        'GCNII',         # GCNII (lamda=0.5, alpha=0.1 by default)
        'M2MGNN',        # M2M-GNN (c=4, beta=0.5 by default)
        'G2GNN',         # G2-GNN with gradient gating
        'BernNet',       # BernNet with Bernstein polynomials
        'GPRGNN',        # GPR-GNN with Generalized PageRank
        'APPNP',         # APPNP with personalized PageRank
        'LRGNN',         # LRGNN with low-rank matrix factorization
        'CMGNN',         # CMGNN with connection matrix
        'H2GCN',         # H2GCN with 1-hop and 2-hop aggregation
        'GGCN',          # GGCN with signed attention
        'GBKGNN',        # GBK-GNN with gated bi-kernel
        'GloGNN',        # GloGNN with global homophily
        'HAT',           # HAT with hyperbolic attention
        'AEROGNN',       # AERO-GNN with adaptive multi-hop propagation
        'OrderedGNN',    # OrderedGNN with temporal message passing
        'N2',            # N2 with dynamic message passing
    ]

    # Argument parser
    parser = argparse.ArgumentParser(
        description='Hyperparameter optimization for GNN models using Optuna',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f'''
Available Models:
  PRAT_sig   : PRAT with signature initialization
  PRAT_ones  : PRAT with ones initialization
  GATConv    : Graph Attention Network (original)
  GATv2Conv  : Graph Attention Network v2
  GCN        : Graph Convolutional Network
  SAGE       : GraphSAGE (Graph Sample and Aggregate)
  GIN        : Graph Isomorphism Network
  ScaledDot  : Scaled Dot-Product Attention
  CPGNN      : Compatibility-based GNN (for heterophily)
  ACMGCN     : ACM-GCN (use_identity=True by default)
  FAGCN      : Frequency Adaptive GCN (eps=0.2 by default)
  GCNII      : GCNII with initial residual and identity mapping (lamda=0.5, alpha=0.1)
  M2MGNN     : M2M-GNN with multi-channel message passing (c=4, beta=0.5)
  G2GNN      : G2-GNN with gradient gating (conv_type=GAT by default)
  BernNet    : BernNet with Bernstein polynomial filters (K=10 by default)
  GPRGNN     : GPR-GNN with Generalized PageRank (K=10, alpha=0.1 by default)
  APPNP      : APPNP with personalized PageRank (K=10, alpha=0.1 by default)
  LRGNN      : LRGNN with low-rank matrix factorization (k=10 by default)
  CMGNN      : CMGNN with connection matrix (lambda_=0.5 by default)
  H2GCN      : H2GCN with 1-hop and 2-hop aggregation (k=2 by default)
  GGCN       : GGCN with degree-aware signed attention (use_decay=True by default)
  GBKGNN     : GBK-GNN with gated bi-kernel message passing (dim_size=16 by default)
  GloGNN     : GloGNN with global homophily (orders_func_id=2 by default)
  HAT        : Hyperbolic Attention Network (trainable_curvature=True by default)
  AEROGNN    : AERO-GNN with adaptive multi-hop propagation (lambd=1.0, nlayers mapped to iterations)
  OrderedGNN : OrderedGNN with temporal message passing (chunk_size=16, tm=True, diff_or=True by default)
  N2         : N2 with dynamic message passing and pseudo-nodes (n_q=8, n_pnode=256 by default)

Available Datasets:
  Heterophilic: cornell, texas, chameleon, squirrel, film
  Homophilic  : cora, citeseer, pubmed

Examples:
  # Tune only CPGNN
  python hyperparams_tuning.py --models CPGNN

  # Tune PRAT_sig and GATv2Conv
  python hyperparams_tuning.py --models PRAT_sig GATv2Conv

  # Tune on specific datasets
  python hyperparams_tuning.py --models PRAT_sig --datasets cora citeseer

  # Tune on heterophilic datasets only
  python hyperparams_tuning.py --models ACMGCN --datasets cornell texas chameleon squirrel film

  # Quick test with few trials
  python hyperparams_tuning.py --models PRAT_sig --datasets cora --n_trials 10 --val_splits 2
        '''
    )

    parser.add_argument(
        '--models',
        nargs='+',
        choices=AVAILABLE_MODELS,
        default=['PRAT_sig'],
        help='Models to optimize (default: PRAT_sig GATv2Conv)'
    )

    parser.add_argument(
        '--datasets',
        nargs='+',
        choices=ALL_DATASETS,
        default=None,
        help='Datasets to use (default: all datasets)'
    )

    parser.add_argument(
        '--n_trials',
        type=int,
        default=50,
        help='Number of Optuna trials per model-dataset pair (default: 50)'
    )

    parser.add_argument(
        '--val_splits',
        type=int,
        default=3,
        help='Number of validation splits during optimization (default: 3)'
    )

    parser.add_argument(
        '--n_eval_splits',
        type=int,
        default=10,
        help='Number of evaluation splits for final testing (default: 10)'
    )

    parser.add_argument(
        '--timeout',
        type=int,
        default=None,
        help='Timeout per trial in seconds (default: None)'
    )

    parser.add_argument(
        '--save_prefix',
        type=str,
        default='hpopt',
        help='Prefix for output files (default: hpopt)'
    )

    args = parser.parse_args()

    # Print configuration
    datasets_to_use = args.datasets if args.datasets else ALL_DATASETS
    print("=" * 80)
    print("HYPERPARAMETER TUNING CONFIGURATION")
    print("=" * 80)
    print(f"Models to optimize: {args.models}")
    print(f"Datasets to use: {datasets_to_use}")
    print(f"Trials per (model, dataset): {args.n_trials}")
    print(f"Validation splits: {args.val_splits}")
    print(f"Evaluation splits: {args.n_eval_splits}")
    print(f"Timeout per trial: {args.timeout if args.timeout else 'None (unlimited)'}")
    print(f"Save prefix: {args.save_prefix}")
    print("=" * 80)
    print()

    # Run hyperparameter optimization
    all_results = run_hyperparameter_optimization(
        model_list=args.models,
        dataset_list=args.datasets,
        n_trials=args.n_trials,
        val_splits=args.val_splits,
        n_eval_splits=args.n_eval_splits,
        timeout=args.timeout,
        save_prefix=args.save_prefix
    )

    # Print result summary
    print_optimization_summary(all_results)

    # Generate config file
    generate_best_configs(all_results, output_path='best_configs.py')

    # Generate CSV file
    timestamp = all_results['metadata']['timestamp']
    generate_results_csv(all_results, output_path=f'{args.save_prefix}_results_{timestamp}.csv')
