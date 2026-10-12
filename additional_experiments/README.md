# Additional experiments

Additional runs beyond the main tables, packaged so every number can be traced back to a script,
a config and an artifact.

Nothing here changes the main tables. These runs are ablations, controls and added baselines.

## Layout

```
additional_experiments/
  scripts/    runners and analysis scripts, as they were executed
  configs/    the exact YAML passed to train_single_config.py for each run
  results/    the artifacts every quoted number was read from
```

The Platonov harness under `experiments/benchmark_data/platonov/` is updated on this branch to the
version that produced these results. See "Harness changes" below.

## Environment

Single A100 80GB. Python 3.12 with torch 2.4.0+cu118, dgl 2.4.0+cu118, torch_geometric 2.8.0,
numpy 2.4.4, scipy 1.17.1, scikit-learn 1.8.0.

Scripts carry absolute paths from the machine they ran on, mostly `/home/sky/prat/...` for the working
tree and `/home/sky/prat/heterophilous_venv/bin/python` for the interpreter. They are kept verbatim as
a record of what was executed; adjust the three path variables at the top of each runner before
re-running elsewhere.

## Harness changes

Five files under `experiments/benchmark_data/platonov/` differ from `main`. All are additive, and the
default behaviour is unchanged, so existing configs reproduce as before.

`modules.py`. `PRATModule._init_D` gains four initialization controls beyond the paper's `signature`
and `ones`. They separate the two things the signature carries, its sign pattern and its magnitude
spectrum:

| `init_type` | what it sets | what it isolates |
|---|---|---|
| `abs_pos` | absolute eigenvalues under the softplus constraint | magnitudes, no negative directions |
| `sign` | sign of each eigenvalue at the uniform magnitude of `ones` | sign pattern, no magnitudes |
| `flip` | negated eigenvalues | magnitudes, inverted sign pattern |
| `random` | same negative count, magnitudes drawn at the signature scale, seeded by `init_seed` | any indefinite metric of matching inertia |

Permuting the signature entries is not a control here: `W_q` is randomly initialised, so only the
multiset of diagonal values is a real variable.

`model.py`, `train_single_config.py`. Thread `freeze_metric` and `init_seed` through to the module,
and add `--split0-signature`.

`train.py`. `compute_signature_eigenvalues(dataset, split=0)` now takes a split index. The default of 0
is the behaviour every reported Platonov run used, where one signature is estimated once and reused
across the ten splits. `train.py` and `train_single_config.py` now re-estimate it for every split from
that split's training labels, and `train_single_config.py --split0-signature` restores the single
estimate. `train_single_config.py` records every split's spectrum in the output YAML under
`sig_eigenvalues_per_split`.

`datasets.py`. Metric computation on the binary AUC datasets, unchanged in behaviour.

## Experiment index

Each row gives the question the experiment answers, what to run, and the artifact the quoted numbers
come from.

### Ablations and initialization controls

| Experiment | Script | Artifacts | Headline |
|---|---|---|---|
| Three-way ablation on the five large Platonov datasets and the filtered pair. PRAT against a positive-definite metric and against a frozen metric | `prat_pos_platonov.sh`, `prat_fixed_platonov.sh` | `{dataset}_{sig,pos,fixed}.yaml` | Forcing positive definiteness costs 2.60 points on roman-empire and 2.06 on filtered Chameleon, and nothing beyond noise where the signature has no negative eigenvalue |
| Initialization controls, the 2x2 of sign information against magnitude information, on the two indefinite benchmarks | `e10_init_controls.sh`, analysed by `e10_analyze.py`, types verified by `verify_init_types.py` | `e10_init_controls.json`, `init_*.yaml`, `configs/cfg_*.yaml` | On roman-empire only removing the negative directions loses (`abs_pos` 87.91, p = 0.002). On filtered Chameleon the magnitudes matter too, with random draws of matching inertia losing 1.6 to 3.0 points |
| Per-split signature re-estimation, all seven Platonov datasets | `run_persplit.sh` | `results/persplit_signature_rerun.json` | Every difference from the reused estimate is inside the split standard deviation; the sign-conditional gap holds on roman-empire at +2.49, p = 0.002 |

### Label dependence

| Experiment | Script | Artifacts | Headline |
|---|---|---|---|
| Signature stability under label subsampling and label noise, 100 repeats per condition | `sig_stability_abs_v2.py` (earlier passes `sig_stability.py`, `sig_stability_abs.py`) | `sig_stability_abs_v2.json` | Sign agreement at 10 percent of training labels is 0.88 on roman-empire and 0.11 on Cornell, so the estimate survives on large graphs and collapses on the 183-node ones |
| Accuracy when only the initialization is corrupted, by subsampling or flipping training labels | `noisy_init_eval.py` | `noisyinit_*.json` | At most 0.11 points on roman-empire and 1.5 on filtered Chameleon |
| Label-free initialization from k-means pseudo-labels, and an uninformed identity baseline | `labelfree_init_eval.py` | `labelfree_*.json` | 90.10 against 90.16 on roman-empire and 42.70 against 42.45 on filtered Chameleon; identity loses 2.6 points |
| Training-split spectra of all seven ablation datasets, with inertia at three thresholds | recovered from run logs | `train_split_spectra.json` | Filtered Chameleon has an informative second direction at 10.8 percent of the first; filtered Squirrel has 3.2 percent, which is why the sign-conditional gap appears on one and not the other |

### Added baselines

| Experiment | Script | Artifacts | Headline |
|---|---|---|---|
| MLP as the graph-agnostic reference on the Table 3 splits, 30 trials | `e8_mlp_acmgcn.sh` | `e8_mlp_results.json` | Cornell 74.59, Texas 79.19, Actor 37.57; MLP takes Cornell and ties Actor |
| Graph Transformer and GT-sep from the official implementation, per-dataset search | `official_gt_grid.py`, `official_gt_pei.py`, `gt_grid_finish.py`, `gt_lr_probe.py`, `gt_homophilic*.py` | `official_gt_grid*.json`, `gt_homophilic*.json` | GT reaches 68.71 on Chameleon and 56.83 on Squirrel, within noise of PRAT |
| Q-GCN ported and tuned, including a matched-budget re-search on the WebKB pair | `qgcn_hpo.py`, `qgcn_webkb_tune.py`, `qgcn_cornell_texas_diag.py`, `qgcn_homophilic*.py`, `qgcn_pubmed_sweep.py`, `qgcn_paper_config.py` | `qgcn_*.json` | Cornell 45.68 and Texas 61.62 after matched search; the diagnostic shows both Q-GCN and GCN sit at the majority-class level there |
| HAT on the Poincare ball | run under the added-baseline protocol | `step6_hat_results_*.csv` | 66.49 Cornell, 78.65 Texas, 88.36 Cora |
| Synthetic study extended to FAGCN and CPGNN | `e4_fagcn.py`, `e4_fagcn_partA_only.py`, `e4_runner.py`, `e11_cpgnn_synthetic.py` | `e4_*.json`, `e11_cpgnn_synthetic.json` | At h_E = 0.1, PRAT 80.30, CPGNN 75.90, FAGCN 30.20 |
| PRAT per-split values on the standard suite, for paired tests against GT and MLP | `prat_persplit_rerun.py` | `prat_persplit_standard.json` | Paired Wilcoxon against GT gives p = 0.16 on Chameleon and p = 0.70 on Squirrel |

### Analysis and reporting

| Experiment | Script | Artifacts | Headline |
|---|---|---|---|
| Friedman test and mean ranks on both suites | `w2_friedman_ranks.py` | `w2_friedman_ranks.json` | Standard suite chi2 = 44.131, Platonov chi2 = 65.743 with PRAT at mean rank 1.857 |
| Welch and exact paired Wilcoxon per dataset | `w1_significance_tests.py` | `w1_significance_tests.json` | roman-empire against GAT-sep p = 3.91e-5; four comparisons are statistical ties |
| Correlation between the negative-eigenvalue count and what signed or high-pass baselines gain over GCN | `a1_signature_gain_correlation.py` | `a1_signature_gain_correlation.json` | rho of 0.23, 0.33 and 0.60, none significant at eight datasets |
| Machine extraction of the submitted Tables 3 and 4, cross-checked against the Overleaf source | `build_paper_tables.py` | `paper_tables.json` | 293 cells parsed, no mismatch against the source |
| Metric evolution during training, sign preservation and drift | `metric_evolution.py` | `evolution_*.json` | 97 to 100 percent of entries keep their initial sign; cosine to initialization above 0.985 |
| Measured training cost against GAT and GT | `e12_compute_profile.py` | `e12_compute_profile.json` | questions 88.7 ms per step against GAT 91.2 and GT 175.2, peak memory 1.03 times GAT |
| Robustness re-runs of the small PyG datasets | `pyg_small_robust.py` | `pyg_small_robust.json` | reported for reference only |
| Multi-seed evaluation, three training seeds on the five large datasets | `queue*.sh` with `configs/cfg_*_seed*.yaml` | `*_sig_seed7.yaml`, `*_sig_seed123.yaml` | Seed-to-seed deviation 0.06 to 0.47 against split-to-split 0.56 to 1.00 |

The `queue*.sh`, `run_additional_exps.sh`, `queue2.sh`, `e4_after_e7.sh` and `e7_after_e5.sh`
scripts are the serial launchers that chained these runs on one GPU. They are included so the order and
the exact flags are recoverable, not because they are needed to reproduce any single result.

## Reproduction notes

Ablation and control runs use the matched configuration in `configs/`, evaluated with
`--final-eval-splits 10 --eval-every 1 --patience 2000` and seed 42. The PRAT rows of that matched run
reproduce the published Table 4 within 0.24 points, which is why the responses compare variants inside
it rather than against the paper's own numbers.

Added baselines on the Table 3 splits use 30 Optuna trials selected on three validation splits, then a
ten-split evaluation, which is the protocol the paper uses for its own baseline sweeps.

`build_paper_tables.py` needs the submitted PDF and, optionally, the Overleaf `.tex`; neither is in this
repository.

Some scripts read `PRAT_private/`, an internal working copy of this repository that was used on the
cluster. Point those paths at this checkout instead.
