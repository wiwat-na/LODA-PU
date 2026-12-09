# LODA-PU: truncation-corrected delay weighting for positive-unlabeled learning

Code and per-scenario results for the paper

> M. Obthong and W. Sriphum, *Truncation-corrected delay weighting for positive-unlabeled fraud detection with late-arriving labels*, submitted to Expert Systems with Applications.

Fraud and money-mule labels arrive late, so at training time many illicit accounts still look unlabeled, and the labeled ones over-represent early and quickly reported cases. LODA-PU (Latent-Onset Delay-Aware PU learning) fits the reporting-delay distribution from labeled accounts with a likelihood that corrects for right truncation, and weights each labeled positive by 1 / F_d(T − τ), the inverse probability that its delay had elapsed by the cut-off T. The weights are used in an EM-type SAR-PU procedure and can be attached unchanged to a bagging PU learner (LODA-Bag). An optional latent-onset hazard model over causal snapshots of the transaction graph gives the onset distribution for unlabeled accounts; in the paper's factorial ablation the weighting, not the onset model, produces the gains.

## Repository layout

| path | content |
|---|---|
| `lodapu.py` | LODA-PU: delay model (`Delay`, `DelayAFT`), latent-onset hazard (`OnsetModel`), SAR-PU EM with IPW positives (`sar_em`), DFM baseline (`dfm`) |
| `baselines.py` | BaggingPU and LODA-Bag plug-in, nnPU, SAR-EM (Bekker et al.), DLA-DF (adapted), SIGN features |
| `pugnn.py` | PU-GNN baseline (bidirectional GATv2 + nnPU risk) |
| `prepare.py`, `features.py` | AMLworld CSV → transactions, accounts (onset = first laundering transaction), window and causal slot features |
| `paysim_prepare.py` | PaySim → same format (destination accounts, train steps 1–248, test 497–743, balance columns dropped); with a third argument S it builds a rolling window (train hours S to S+248, test the next 248 hours) |
| `run_hi_small.py` | runner for account-level data (AMLworld, PaySim); settings by environment variables (see the top of the file) |
| `run_elliptic.py` | runner for Elliptic (transaction nodes, onset observed) |
| `make_tex_tables.py`, `fold_stats.py`, `revision_stats.py`, `fig_headroom.py` | LaTeX tables, Figure 2 and the statistics quoted in the manuscript |
| `main_table.py`, `ell_table.py`, `plugin_table.py`, `auto_rule.py`, `headroom.py`, `fig_headroom.py`, `gonogo.py`, `summarize.py` | tables and figure from the per-scenario CSVs |
| `scripts/` | `prepare_data.sh`, `run_paysim.sh`, `run_revision.sh`, `run_folds.sh`, `run_elliptic.sh`, `run_amlworld.sh`, `make_tables.sh` |
| `results/raw/` | one row per (data set, delay mechanism, mean delay, reporting rate c, seed, method) |
| `results/tables/` | tables and figure rebuilt from `results/raw/`; `results/tables/tex/` holds the LaTeX tables exactly as included in the manuscript |
| `data/README.md` | where to download the data |

## Installation

Python 3.11 or newer.

```bash
pip install -r requirements.txt
```

## Reproducing the paper

**Tables and figure from the stored results (a few seconds, no data needed):**

```bash
bash scripts/make_tables.sh
```

| manuscript item | file in `results/tables/` | script |
|---|---|---|
| Table: PaySim results (ten baselines) | `tex/paysim.tex` | `make_tex_tables.py` |
| Table: Elliptic results | `tex/elliptic.tex` (+ `tex/elliptic_tests.md`) | `make_tex_tables.py` |
| Table: factorial ablation, weighting × onset model | `tex/ablation.tex` (+ `tex/ablation_diag.md`) | `make_tex_tables.py` |
| Table: reporting-rate sensitivity | `tex/csens.tex` | `make_tex_tables.py` |
| Table: practical metrics (P@K, R@K, lift) | `tex/practical.tex` | `make_tex_tables.py` |
| Table: rolling temporal windows | `tex/folds.tex` (+ `fold_stats.md`) | `fold_stats.py` |
| Table: retrospective oracle comparison | `tex/headroom.tex` | `make_tex_tables.py` |
| Figure 2: oracle reference vs gain | `fig_headroom.pdf` (+ `fig_headroom_points.md`) | `fig_headroom.py` |
| CIs and raw/Holm p values quoted in the text | `revision_stats.md` | `revision_stats.py` |
| Earlier summary tables (markdown) | `paysim_main_table.md`, `elliptic_table.md`, `plugin_table.md`, `auto_rule.md`, `headroom.md`, `paysim_delay_grid.md`, `amlworld_hi_grid1.md` | `main_table.py`, `ell_table.py`, `plugin_table.py`, `auto_rule.py`, `headroom.py`, `gonogo.py`, `summarize.py` |

Delay-model diagnostics (KS distance, onset accuracy, estimated c) are columns of the CSVs in `results/raw/` (`F_ks`, `F_naive_ks`, `F_median`, `F_family`, `onset_slot_acc`, `onset_slot_mae`, `c_hat`, `prior_hat`).

**Full re-run from the raw data:**

```bash
bash scripts/prepare_data.sh data/raw            # after downloading the data, see data/README.md
bash scripts/run_paysim.sh
bash scripts/run_revision.sh                    # ablation, c sensitivity, practical metrics
bash scripts/run_folds.sh                       # rolling temporal windows
bash scripts/run_elliptic.sh data/raw/elliptic_bitcoin_dataset
bash scripts/run_amlworld.sh
bash scripts/make_tables.sh
```

The runners are resumable and skip finished scenarios, so delete or rename the CSVs in `results/raw/` to recompute them. Run one job at a time: LightGBM uses all cores, and parallel jobs on a 4-core machine slow each other down sharply. On a 4-core, 15 GB machine an EM method takes about one minute per PaySim scenario and PU-GNN about 22 minutes per PaySim scenario (about 2 minutes on Elliptic).

## Simulated label process

All data sets have ground truth for the entities used (Elliptic: nodes with a known class), and labels are withheld by a controlled process: an illicit entity with onset τ and delay d is labeled if τ + d ≤ T (end of the training window) and, independently, with probability c (the reporting rate). Delays are log-normal (σ = 1) with the stated mean. Under the *iid* mechanism, the delay does not depend on the entity. Under *illicit* (PaySim) or *degree* (Elliptic), it is scaled by exp(−z_v), where z_v is the standardised log count of illicit transactions or the log degree. Seeds fix the labels, so every method sees the same labeled set within a scenario.

## Notes on baselines

- **nnPU** uses the logistic loss, because the sigmoid loss collapsed at a class prior near 1%.
- **DFM** (Chapelle, KDD 2014) uses an exponential delay with a log-linear rate, an observed clock (time since first activity), and LightGBM for the conversion model.
- **PU-GNN** (Choi et al., arXiv:2211.08604) is re-implemented with two bidirectional GATv2 layers, a skip connection, and the nnPU risk with the true prior. The behaviour-log encoder (the data have no behaviour logs) and GraphSMOTE are not reproduced. On Elliptic, it uses the sigmoid loss as in the original paper, with hidden size 64, learning rate 5e-3, and early stopping on the held-out nnPU risk. On PaySim the sigmoid loss collapsed (`results/raw/r5_sigmoid_probe.csv`), so it uses the logistic loss, hidden size 32, learning rate 1e-2, and 60 full-batch epochs, run with 3 of the 5 seeds.
- **Oracle e + IPW** uses the true propensity and the true c. It is a reference for the available gain, not a method.

## Data

The raw data are not redistributed here. See `data/README.md` for where to download each data set.

## Citation

If you use this code, please cite the paper above (the reference will be updated on publication).

## License

MIT, see `LICENSE`.

## Note on run-to-run variation

Within a scenario, all methods draw their cross-fitting folds and the subsample of unlabeled accounts from one random stream, so a method's result depends on which methods ran before it in the same call. Re-running LODA-IPW in the revision runs (`rev_*.csv`, method `em_haz_1`) gives a mean PaySim test AUPRC of 0.135 at c = 0.3, against 0.140 in the main runs (`ipw_*.csv`, method `loda_ipw`); the algorithm is the same. Paired comparisons in the paper always use methods from the same run.
