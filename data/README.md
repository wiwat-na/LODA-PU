# Data

The raw data are public and are not redistributed in this repository. Download them into `data/raw/` and run
`bash scripts/prepare_data.sh data/raw`.

| data set | file(s) needed | source |
|---|---|---|
| PaySim (Lopez-Rojas et al., EMSS 2016) | `PS_20174392719_1491204439457_log.csv` | Kaggle, "Synthetic Financial Datasets For Fraud Detection": https://www.kaggle.com/datasets/ealaxi/paysim1 |
| Elliptic (Weber et al., KDD Workshop 2019) | folder `elliptic_bitcoin_dataset/` with `elliptic_txs_features.csv`, `elliptic_txs_classes.csv`, `elliptic_txs_edgelist.csv` | Kaggle, "Elliptic Data Set": https://www.kaggle.com/datasets/ellipticco/elliptic-data-set |
| AMLworld HI-Small, LI-Small (Altman et al., NeurIPS 2023 Datasets and Benchmarks) | `HI-Small_Trans.csv`, `LI-Small_Trans.csv` | Kaggle, "IBM Transactions for Anti Money Laundering (AML)": https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml ; see also https://github.com/IBM/AML-Data |

`prepare_data.sh` writes the processed folders `data/hi`, `data/li`, `data/paysim` and the rolling-window folders `data/paysim_f0`, `data/paysim_f124`, `data/paysim_f248`. If your PaySim CSV has a different
name, edit the last line of the script. Elliptic is read directly from its folder by `run_elliptic.py`.
