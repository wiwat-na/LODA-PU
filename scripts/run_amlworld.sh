#!/bin/bash
# AMLworld HI-Small and LI-Small runs (train days 0-5, test 5-10; iid delays of 1/2 days).
set -e; cd "$(dirname "$0")/.."
MEANS=0.5,1,2 CS=0.3,0.1 SEEDS=0,1,2 python run_hi_small.py data/hi results/raw/grid1.csv
MEANS=1,2 CS=0.3 SEEDS=0,1,2 METHODS=loda_ipw,oracle_ipw python run_hi_small.py data/hi results/raw/hi_ipw.csv
MEANS=1,2 CS=0.3,0.1 SEEDS=0,1,2,3,4 METHODS=naive,scar,loda,loda_ipw,oracle_ipw python run_hi_small.py data/li results/raw/li_ipw.csv
# exploratory headroom checks on HI-Small (not in the paper tables)
DELAY_MODE=illicit MEANS=1,2,3 CS=0.3 SEEDS=0,1,2 METHODS=naive,scar,loda,oracle_e python run_hi_small.py data/hi results/raw/grid2_illicit.csv
MEANS=3,4 CS=0.3 SEEDS=0,1,2 METHODS=naive,scar,loda,oracle_e python run_hi_small.py data/hi results/raw/grid3_long.csv
