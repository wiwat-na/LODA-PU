# Reproduction log

This file records how the stored results in `results/raw/` were produced and how they were checked. Every row of a CSV is one (data set, delay mechanism, mean delay, reporting rate c, seed, method) scenario.

## Environment

- Linux x86_64 cloud sandbox, 4 CPU cores, 15 GB RAM, no GPU.
- Python 3.13.18. Exact package versions: `requirements-lock.txt`. `requirements.txt` gives the looser ranges.
- One job at a time. LightGBM uses all cores (`num_threads=4`), so parallel jobs, including `pytest`, slow each other down sharply.

## Input data

The raw files are not redistributed. `data/CHECKSUMS.sha256` lists the sha256 of the downloaded archives and of the CSVs extracted from them. Each `*.manifest.json` next to a CSV also records short hashes of the prepared parquet files and of the code used for that run.

## Random streams

`RNG_PROTOCOL=2` (default since review round 2) uses common random numbers:

- Labels are drawn once per scenario from the seed and shared by all methods. The round-3 runs also record `labels_sha` and `folds_sha`.
- Each method then draws its folds and subsamples from its own fresh stream with the same seed.
- LightGBM runs with `deterministic=True` and `force_row_wise=True`.

As a result, a method's value does not depend on which other methods ran in the same job.

## Runs by review round

| round | script | CSVs | runtime (4 cores) |
|---|---|---|---|
| 2 | `scripts/run_round2_p0.sh` | `p0_ell_*`, `p0_ps_*` | about 1.5 days |
| 2 | `scripts/run_round2_p1.sh` | `p1_ell20_*`, `p1_aml_*`, `p1_stab_*`, `p1_ps20_*` | about 2 days |
| 3 | `scripts/run_round3.sh` | `r3_ell_degree.csv`, `r3_ps_rec_{iid,illicit}.csv`, `r3_ps_iter_{iid,illicit}.csv` | about 21 h |
| earlier | `run_paysim.sh`, `run_revision.sh`, `run_folds.sh`, `run_elliptic.sh`, `run_amlworld.sh` | other CSVs (`RNG_PROTOCOL=1`) | see the scripts |

## Code changes in round 3 and their effect on stored results

Round 3 added three things:

- recency-weight controls: `bag_w_{lin,exp,rank}` and `em_const_{lin,exp,rank}`;
- untruncated AFT weights: `bag_w_xu` and `lodax_ipw_u`;
- iteration traces: `meth@trace=64`.

It also added the `labels_sha` and `folds_sha` columns. These additions do not change any existing method. Two checks confirm this:

- **BaggingPU with truncated weights (`bag_w_t`).** Re-run in all 80 PaySim c = 0.3 scenarios of `r3_ps_rec_*`, it reproduces the round-2 values (`p0_ps_*`, `p1_ps20_*`) exactly (maximum absolute difference 0).
- **LODA-IPW (`em_haz_1`).** In `r3_ps_iter_*`, the iteration-4 checkpoint equals the stored round-2 result of the same scenario (for example, test AUPRC 0.106568 for iid, mean 5 d, seed 0).

## Tests

`python -m pytest tests` (run with no other job active):

- `tests/test_leakage.py`: features use no transaction after the cut-off or slot, and no label enters the features. The truncated delay fit is unbiased on simulated data. Elliptic edges connect nodes of the same time step (needs `ELLIPTIC_DIR`).
- `tests/test_isolation.py`: every line of the runners that reads ground truth is classified (simulation, oracle reference, metric, or documented exception); `tests/provenance_log.txt` is the audit output. Non-oracle methods receive no ground-truth array. A synthetic SAR-EM run is reproducible, and its trace checkpoints equal separate fixed-iteration runs.

## Tables

`bash scripts/make_tables.sh` rebuilds every table in `results/tables/` from `results/raw/`. The files in `results/tables/tex/` are byte-identical to the tables included in the manuscript and supplement. This was checked from a fresh unzip of the package.
