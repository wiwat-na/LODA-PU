# LODA-PU: truncation-corrected delay weighting for positive-unlabeled learning

Code and per-scenario results for the paper

> W. Sriphum and M. Obthong, *Delay-aware propensity weighting for positive-unlabeled fraud detection with late-arriving labels*, submitted to Knowledge-Based Systems.

Fraud and money-mule labels arrive late, so at training time many illicit accounts still look unlabeled, and the labeled ones over-represent early and quickly reported cases. LODA-PU (Latent-Onset Delay-Aware PU learning) fits the reporting-delay distribution from labeled accounts with a likelihood that corrects for right truncation, and weights each labeled positive by 1 / F_d(T − τ), the inverse probability that its delay had elapsed by the cut-off T. The weights are used in an EM-type SAR-PU procedure and can be attached unchanged to a bagging PU learner (LODA-Bag). An optional latent-onset hazard model over causal snapshots of the transaction graph gives the onset distribution for unlabeled accounts; in the paper's factorial ablation most of the gain comes from the weighting, and the onset model adds a smaller part on PaySim. On PaySim a simple recency weight matched in effective sample size does about as well as the delay weights; on Elliptic, where the delay depends on covariates, only the truncation-corrected covariate (AFT) delay model helps.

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
| `make_tex_tables_r2.py`, `make_tex_tables_r3.py`, `p0_stats.py` | LaTeX tables of the current manuscript (`_r2`: main tables with seed-level inference; `_r3`: recency-weight controls, AFT truncation ablation and iteration traces of review round 3) and the PaySim primary contrasts |
| `make_tex_tables.py`, `fold_stats.py`, `revision_stats.py`, `fig_headroom.py` | tables, figure and statistics of the previous version; `fold_stats.py` still builds the rolling-window table |
| `tests/test_leakage.py` | unit tests: no feature uses transactions after the cut-off or slot, no label enters the features, the truncated delay fit is unbiased, Elliptic edges stay within a time step (`ELLIPTIC_DIR=... python -m pytest tests`) |
| `tests/test_isolation.py`, `tests/provenance_log.txt` | ground-truth provenance audit: every runner line that reads true labels, onsets or delays is classified (simulation, oracle reference, metric, documented exception); learners take no ground-truth argument; SAR-EM is reproducible and its trace checkpoints are exact |
| `main_table.py`, `ell_table.py`, `plugin_table.py`, `auto_rule.py`, `headroom.py`, `fig_headroom.py`, `gonogo.py`, `summarize.py` | tables and figure from the per-scenario CSVs |
| `scripts/` | `run_round2_p0.sh`, `run_round2_p1.sh`, `run_round3.sh` (current results), `prepare_data.sh`, `run_paysim.sh`, `run_revision.sh`, `run_folds.sh`, `run_elliptic.sh`, `run_amlworld.sh`, `make_tables.sh` |
| `results/raw/` | one row per (data set, delay mechanism, mean delay, reporting rate c, seed, method) |
| `results/tables/` | tables and figure rebuilt from `results/raw/`; `results/tables/tex/` holds the LaTeX tables exactly as included in the manuscript |
| `data/README.md` | where to download the data |

## Installation

Python 3.11 or newer.

```bash
pip install -r requirements.txt
```

`requirements-lock.txt` gives the exact versions used for the reported runs, `data/CHECKSUMS.sha256` the checksums of the input files, and `REPRODUCTION_LOG.md` how the stored results were produced and checked.

## Reproducing the paper

**Tables and figure from the stored results (a few seconds, no data needed):**

```bash
bash scripts/make_tables.sh
```

| manuscript item | file in `results/tables/` | script | raw CSVs |
|---|---|---|---|
| Table: PaySim, all methods (5 seeds) | `tex/paysim.tex` | `make_tex_tables_r2.py` | `p0_ps_*` |
| Table: primary contrasts, 20 seeds | `tex/primary.tex` | `make_tex_tables_r2.py` | `p0_ps_*`, `p1_ps20_*`, `p0_ell_*`, `p1_ell20_*` |
| Table: Elliptic | `tex/elliptic.tex` | `make_tex_tables_r2.py` | `p0_ell_*`, `p1_ell20_*` |
| Table: weight types (untruncated / truncated / oracle / AFT) | `tex/weights.tex` | `make_tex_tables_r2.py` | `p0_*` |
| Table: factorial ablation, weighting × onset model | `tex/ablation.tex` | `make_tex_tables_r2.py` | `p0_ps_*` |
| Table: reporting-rate sensitivity | `tex/csens.tex` | `make_tex_tables_r2.py` | `p0_ps_*` |
| Table: practical metrics (P@K, R@K, lift) | `tex/practical.tex` | `make_tex_tables_r2.py` | `p0_ps_*` |
| Table: rolling temporal windows (previous random-stream protocol) | `tex/folds.tex` (+ `fold_stats.md`) | `fold_stats.py` | `fold*` |
| Table: retrospective oracle comparison | `tex/headroom.tex` | `make_tex_tables_r2.py` | all `p0_*`, `p1_*` |
| Table: AMLworld core grid | `tex/aml.tex` | `make_tex_tables_r2.py` | `p1_aml_*` |
| Table: weight floor and iterations | `tex/stability.tex` | `make_tex_tables_r2.py` | `p1_stab_*`, `p0_ps_*` |
| Table: simple recency weights and the truncated/untruncated AFT comparison (R06) | `tex/recency.tex` (+ `tex/r06_contrasts.csv`) | `make_tex_tables_r3.py` | `r3_ps_rec_*`, `r3_ell_degree.csv`, `p0_ps_*`, `p1_ps20_*` |
| Supplementary Table S6: iteration traces (R04) | `tex/trace.tex` | `make_tex_tables_r3.py` | `r3_ps_iter_*` |
| PaySim primary contrasts quoted in the text (5 seeds) | `p0_paysim_contrasts.md` | `p0_stats.py` | `p0_ps_*` |
| Previous version: tables, Figure 2, statistics | other files in `results/tables/` | `make_tex_tables.py`, `fig_headroom.py`, `revision_stats.py`, `main_table.py`, … | other CSVs |

Each `p0_*`/`p1_*` and PaySim `r3_*` CSV has a `.manifest.json` with the settings, data and code hashes and package versions of its run. Method names in the CSVs: `em_const_0` = SCAR-EM, `em_haz_1` = LODA-IPW (PaySim, AMLworld), `em_const_{u,1,o}` = SCAR-EM with untruncated / truncated / oracle weights, `bag_w_{u,t,o,x}` = BaggingPU with untruncated / truncated / oracle / AFT weights, `bag_w_xu` = untruncated AFT, `bag_w_{lin,exp,rank}` and `em_const_{lin,exp,rank}` = recency-weight controls matched in effective sample size, `meth@trace=64` = iteration trace with checkpoints (`@ck=k`, `@stop`), `scar` and `loda_ipw` on Elliptic.

Delay-model diagnostics (KS distance, onset accuracy, estimated c) are columns of the CSVs in `results/raw/` (`F_ks`, `F_naive_ks`, `F_median`, `F_family`, `onset_slot_acc`, `onset_slot_mae`, `c_hat`, `prior_hat`).

**Full re-run from the raw data:**

```bash
bash scripts/prepare_data.sh data/raw            # after downloading the data, see data/README.md
bash scripts/run_round2_p0.sh data/raw/elliptic_bitcoin_dataset   # all methods, 5 seeds (Elliptic, PaySim)
bash scripts/run_round2_p1.sh data/raw/elliptic_bitcoin_dataset   # 20 seeds, AMLworld core grid, floor/iterations
bash scripts/run_round3.sh data/raw/elliptic_bitcoin_dataset      # recency controls, AFT ablation, iteration traces (~21 h)
bash scripts/run_folds.sh                                          # rolling temporal windows
bash scripts/make_tables.sh
# previous version: run_paysim.sh, run_revision.sh, run_elliptic.sh, run_amlworld.sh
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

## Note on random streams

Since review round 2 (`RNG_PROTOCOL=2`, the default), every method of a scenario draws its cross-fitting folds and subsamples from its own fresh random stream with the same seed (common random numbers), and LightGBM runs with `deterministic=True`, so a result does not depend on which methods ran before it. Labels are drawn from the scenario stream and are shared by all methods. `RNG_PROTOCOL=1` restores the earlier shared stream, under which the rolling-window runs (`fold*` CSVs) and the previous-version CSVs were produced; there, re-running LODA-IPW changed its PaySim AUPRC by up to 0.005.

`Delay.median()` is a diagnostic only. After most round-2 runs it was changed to return `inf` instead of raising an error when a fit is degenerate (one PaySim scenario, `p1_ps20_illicit_c0.1.csv`, mean 7, seed 18); this does not change any method's result.
