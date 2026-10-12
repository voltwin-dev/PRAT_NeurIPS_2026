"""Per-split PRAT accuracies on the standard benchmarks.

Runs PRAT with the stored January configurations on the same ten Pei splits the
added baselines use, so that GT and MLP can be compared to PRAT with a paired
test instead of a difference of means. Only the per-split values are needed; the
means are not used as paper numbers.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, "/home/sky/prat/PRAT_private")
os.chdir("/home/sky/prat/PRAT_private/experiments/benchmark_data")
sys.path.insert(0, ".")

from hyperparams_tuning import get_data, parse_model_name   # noqa: E402
from utils.utils import set_seed, train_and_evaluate        # noqa: E402

OUT = "/home/sky/prat/results/prat_persplit_standard.json"

# stored best_params of the January runs (source file in the comment)
CONFIGS = {
    "chameleon": dict(nhid=64, nlayers=3, heads=16, drop_in=0.7323017393259661,
                      drop=0.1999963349856511, lr=0.0017532765087670576,
                      weight_decay=2.2377306002940583e-05),   # PRAT_chameleon_results_20260125
    "squirrel": dict(nhid=64, nlayers=2, heads=16, drop_in=0.5497023087226198,
                     drop=0.00435033567757806, lr=0.007593294344946104,
                     weight_decay=8.088819608641879e-05),     # PRAT_fixed_beta_results_20260127
    "cornell": dict(nhid=64, nlayers=1, heads=1, drop_in=0.6914367797059602,
                    drop=0.3697710339569469, lr=0.042739187494186905,
                    weight_decay=0.002752973657278075),       # PRAT_zero_beta_results_20260128
    "film": dict(nhid=64, nlayers=1, heads=1, drop_in=0.3274782742660355,
                 drop=0.012704980855451783, lr=0.007946988997954242,
                 weight_decay=0.008108944676957655),          # PRAT_fixed_beta_results_20260127
}
EPOCHS, PATIENCE = 1000, 100

report = {}
for ds, hp in CONFIGS.items():
    model_class, extra = parse_model_name("PRAT_sig")
    accs = []
    for split in range(10):
        data = get_data(ds, split=split)
        nclass = int(data.y.max().item()) + 1
        set_seed(42)
        model = model_class(nfeat=data.x.size(1), nhid=hp["nhid"], nclass=nclass,
                            nlayers=hp["nlayers"], heads=hp["heads"],
                            drop_in=hp["drop_in"], drop=hp["drop"],
                            data=data, **extra)
        cfg = {"lr": hp["lr"], "weight_decay": hp["weight_decay"],
               "epochs": EPOCHS, "patience": PATIENCE}
        acc = train_and_evaluate(model, data, cfg)
        accs.append(float(acc))
        print(f"  {ds} split {split}: {acc*100:.2f}", flush=True)
    report[ds] = {"config": hp, "mean": round(float(np.mean(accs)) * 100, 2),
                  "std": round(float(np.std(accs)) * 100, 2),
                  "values": [round(a, 6) for a in accs]}
    print(f"{ds}: {report[ds]['mean']} +/- {report[ds]['std']}", flush=True)

with open(OUT, "w") as f:
    json.dump(report, f, indent=1)
print("PRAT PER-SPLIT DONE")
