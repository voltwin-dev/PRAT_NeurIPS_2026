"""Run remaining PRAT experiments on Platonov framework."""
import subprocess
import os
import yaml

EXPS_DIR = os.path.join(os.path.dirname(__file__), 'experiments')

def is_done(dataset, expected_layers):
    """Check if experiment with given num_layers exists with 10 runs."""
    ds_dir = os.path.join(EXPS_DIR, dataset)
    if not os.path.isdir(ds_dir):
        return False
    for name in sorted(os.listdir(ds_dir)):
        prat_dir = os.path.join(ds_dir, name)
        args_file = os.path.join(prat_dir, 'args.yaml')
        metrics_file = os.path.join(prat_dir, 'metrics.yaml')
        if not os.path.isfile(args_file) or not os.path.isfile(metrics_file):
            continue
        with open(args_file) as f:
            args = yaml.safe_load(f)
        with open(metrics_file) as f:
            metrics = yaml.safe_load(f)
        if args.get('num_layers') == expected_layers and metrics.get('num runs') == 10:
            return True
    return False

def run_exp(dataset, layers):
    if is_done(dataset, layers):
        print(f"SKIP {dataset} L={layers} (already done)")
        return
    print(f"RUNNING {dataset} L={layers}...")
    cmd = [
        'python', 'train.py',
        '--dataset', dataset,
        '--model', 'PRAT',
        '--num_layers', str(layers),
        '--hidden_dim', '512',
        '--lr', '3e-5',
        '--dropout', '0.2',
        '--num_runs', '10',
    ]
    result = subprocess.run(cmd, cwd=os.path.dirname(__file__))
    if result.returncode != 0:
        print(f"ERROR: {dataset} L={layers} failed with code {result.returncode}")
    else:
        print(f"DONE {dataset} L={layers}")

if __name__ == '__main__':
    for layers in [1, 2, 3, 4, 5]:
        run_exp('chameleon-filtered', layers)
        run_exp('squirrel-filtered', layers)
    print("\n=== All fair comparison runs complete! ===")
