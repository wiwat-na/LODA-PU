# P0 PaySim summary (test_all_auprc; RNG_PROTOCOL=2; iid+illicit x mean 5/7 x seeds 0-4 = 20 scenarios per c)

## c = 0.3

| contrast | mean diff | 95% CI (seed-block) | wins | raw p | Holm p |
|---|---|---|---|---|---|
| em_haz_1 - scar_em | +0.0247 | [+0.0168, +0.0326] | 20/20 | 1.91e-06 | 1.34e-05 |
| em_haz_1 - dfm | +0.0103 | [+0.0005, +0.0196] | 14/20 | 0.0532 | 0.106 |
| em_haz_1 - sar_em_bd | +0.0208 | [+0.0144, +0.0273] | 19/20 | 9.54e-06 | 3.81e-05 |
| em_const_1 - em_const_0 | +0.0164 | [+0.0110, +0.0219] | 19/20 | 1.91e-05 | 5.72e-05 |
| em_const_1 - em_const_u | +0.0017 | [+0.0002, +0.0032] | 16/20 | 0.0759 | 0.106 |
| bag_w_t - bagging | +0.0270 | [+0.0168, +0.0368] | 20/20 | 1.91e-06 | 1.34e-05 |
| bag_w_t - bag_w_u | +0.0044 | [+0.0030, +0.0058] | 19/20 | 3.81e-06 | 1.91e-05 |
| em_haz_1 - em_const_1 (secondary) | +0.0083 | [+0.0054, +0.0111] | 20/20 | 1.91e-06 | - |
| em_const_o - em_const_1 (secondary) | +0.0021 | [-0.0005, +0.0048] | 10/20 | 0.674 | - |
| oracle_ipw - em_const_0 (secondary) | +0.0314 | [+0.0246, +0.0389] | 20/20 | 1.91e-06 | - |
| lodax_ipw - em_haz_1 (secondary) | -0.0067 | [-0.0099, -0.0042] | 7/20 | 0.0107 | - |
| em_haz_1 - bag_w_t (secondary) | +0.0274 | [+0.0169, +0.0372] | 19/20 | 3.81e-06 | - |

Mean per method:

| method      |   test_all_auprc |
|:------------|-----------------:|
| oracle_ipw  |           0.1446 |
| cfix_2      |           0.1438 |
| em_orc_1    |           0.1401 |
| cfix_1      |           0.1397 |
| cfix_05     |           0.1388 |
| em_haz_1    |           0.1378 |
| em_haz_o    |           0.1376 |
| em_unif_1   |           0.1375 |
| em_haz_u    |           0.1364 |
| em_obs_1    |           0.1362 |
| em_const_o  |           0.1316 |
| lodax_ipw   |           0.1311 |
| em_const_1  |           0.1296 |
| em_const_u  |           0.1279 |
| dfm         |           0.1275 |
| em_unif_0   |           0.1188 |
| em_haz_0    |           0.1184 |
| em_obs_0    |           0.1183 |
| em_orc_0    |           0.1174 |
| sar_em_bd   |           0.117  |
| em_const_0  |           0.1132 |
| bag_w_o     |           0.1114 |
| bag_w_t     |           0.1104 |
| bag_ipw_neg |           0.1066 |
| bag_w_u     |           0.106  |
| bag_ipw     |           0.1048 |
| nnpu        |           0.1005 |
| dladf       |           0.096  |
| sign_nnpu   |           0.0959 |
| naive_ipw   |           0.0876 |
| bagging     |           0.0834 |
| naive       |           0.0817 |

## c = 0.1

| contrast | mean diff | 95% CI (seed-block) | wins | raw p | Holm p |
|---|---|---|---|---|---|
| em_haz_1 - scar_em | +0.0029 | [-0.0043, +0.0075] | 12/20 | 0.43 | 1 |
| em_haz_1 - dfm | +0.0046 | [-0.0003, +0.0096] | 12/20 | 0.143 | 0.715 |
| em_haz_1 - sar_em_bd | +0.0001 | [-0.0037, +0.0039] | 8/20 | 0.475 | 1 |
| em_const_1 - em_const_0 | -0.0002 | [-0.0055, +0.0045] | 12/20 | 0.571 | 1 |
| em_const_1 - em_const_u | +0.0000 | [-0.0018, +0.0020] | 11/20 | 0.869 | 1 |
| bag_w_t - bagging | +0.0135 | [+0.0064, +0.0223] | 19/20 | 3.81e-06 | 2.67e-05 |
| bag_w_t - bag_w_u | +0.0016 | [+0.0007, +0.0027] | 16/20 | 0.00169 | 0.0101 |
| em_haz_1 - em_const_1 (secondary) | +0.0031 | [+0.0002, +0.0064] | 12/20 | 0.202 | - |
| em_const_o - em_const_1 (secondary) | -0.0020 | [-0.0069, +0.0023] | 8/20 | 0.522 | - |
| oracle_ipw - em_const_0 (secondary) | +0.0016 | [-0.0055, +0.0089] | 13/20 | 0.33 | - |
| lodax_ipw - em_haz_1 (secondary) | -0.0031 | [-0.0075, +0.0017] | 8/20 | 0.33 | - |
| em_haz_1 - bag_w_t (secondary) | +0.0170 | [+0.0078, +0.0247] | 17/20 | 0.000708 | - |

Mean per method:

| method      |   test_all_auprc |
|:------------|-----------------:|
| em_obs_0    |           0.1005 |
| em_orc_0    |           0.1004 |
| em_haz_1    |           0.0998 |
| sar_em_bd   |           0.0997 |
| oracle_ipw  |           0.0986 |
| cfix_1      |           0.098  |
| em_obs_1    |           0.0972 |
| em_const_0  |           0.097  |
| lodax_ipw   |           0.0968 |
| em_const_1  |           0.0967 |
| em_const_u  |           0.0967 |
| em_haz_o    |           0.0966 |
| em_orc_1    |           0.0966 |
| em_unif_1   |           0.0965 |
| cfix_05     |           0.0961 |
| cfix_2      |           0.0957 |
| em_unif_0   |           0.0957 |
| em_haz_u    |           0.0954 |
| dfm         |           0.0952 |
| em_haz_0    |           0.0951 |
| em_const_o  |           0.0947 |
| bag_w_o     |           0.0833 |
| bag_w_t     |           0.0829 |
| bag_ipw     |           0.0825 |
| bag_ipw_neg |           0.0817 |
| bag_w_u     |           0.0812 |
| nnpu        |           0.0767 |
| dladf       |           0.0696 |
| bagging     |           0.0694 |
| sign_nnpu   |           0.0684 |
| naive       |           0.0675 |
| naive_ipw   |           0.0624 |

