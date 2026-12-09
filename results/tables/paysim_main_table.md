
## test_new_auprc

### c = 0.3 (20 scenarios)

| method | mean ± sd | n | LODA-IPW − method | LODA-IPW wins | p (Holm) |
|---|---|---|---|---|---|
| Naive PU (LightGBM) | 0.0821 ± 0.0190 | 20 | +0.0578 | 20/20 | 2.3e-05 |
| BaggingPU | 0.0842 ± 0.0165 | 20 | +0.0557 | 20/20 | 2.3e-05 |
| nnPU (MLP, true prior) | 0.1009 ± 0.0341 | 20 | +0.0390 | 20/20 | 2.3e-05 |
| SCAR-EM | 0.1135 ± 0.0338 | 20 | +0.0264 | 20/20 | 2.3e-05 |
| SIGN-nnPU (graph PU) | 0.0964 ± 0.0284 | 20 | +0.0436 | 19/20 | 6.7e-05 |
| PU-GNN (Choi et al., GATv2 + nnPU) | 0.0728 ± 0.0184 | 12 | +0.0623 | 12/12 | 0.00098 |
| SAR-EM (Bekker et al.) | 0.1180 ± 0.0376 | 20 | +0.0219 | 19/20 | 6.7e-05 |
| DFM (Chapelle 2014) | 0.1292 ± 0.0392 | 20 | +0.0107 | 14/20 | 0.0037 |
| DLA-DF (observed clock) | 0.0935 ± 0.0236 | 20 | +0.0465 | 19/20 | 3.1e-05 |
| Observed clock EM | 0.1214 ± 0.0352 | 20 | +0.0185 | 18/20 | 0.00025 |
| LODA (no IPW) | 0.1198 ± 0.0347 | 20 | +0.0201 | 19/20 | 0.00014 |
| LODA-IPW (proposed) | 0.1399 ± 0.0460 | 20 |  |  |  |
| LODA-X-IPW (proposed, covariate delay) | 0.1294 ± 0.0422 | 20 | +0.0106 | 18/20 | 6.7e-05 |
| Oracle e + IPW (upper ref.) | 0.1457 ± 0.0466 | 20 | -0.0058 | 6/20 | 0.048 (unadj.) |

### c = 0.1 (20 scenarios)

| method | mean ± sd | n | LODA-IPW − method | LODA-IPW wins | p (Holm) |
|---|---|---|---|---|---|
| Naive PU (LightGBM) | 0.0679 ± 0.0082 | 20 | +0.0280 | 19/20 | 4.2e-05 |
| BaggingPU | 0.0713 ± 0.0081 | 20 | +0.0246 | 17/20 | 0.0039 |
| nnPU (MLP, true prior) | 0.0771 ± 0.0226 | 20 | +0.0188 | 18/20 | 0.00057 |
| SCAR-EM | 0.0945 ± 0.0265 | 20 | +0.0014 | 11/20 | 1 |
| SIGN-nnPU (graph PU) | 0.0688 ± 0.0203 | 20 | +0.0271 | 20/20 | 2.3e-05 |
| PU-GNN (Choi et al., GATv2 + nnPU) | 0.0575 ± 0.0220 | 12 | +0.0294 | 10/12 | 0.034 |
| SAR-EM (Bekker et al.) | 0.0991 ± 0.0228 | 20 | -0.0033 | 8/20 | 1 |
| DFM (Chapelle 2014) | 0.1021 ± 0.0227 | 20 | -0.0062 | 9/20 | 1 |
| DLA-DF (observed clock) | 0.0716 ± 0.0130 | 20 | +0.0243 | 19/20 | 0.00013 |
| Observed clock EM | 0.0962 ± 0.0231 | 20 | -0.0003 | 11/20 | 1 |
| LODA (no IPW) | 0.0942 ± 0.0235 | 20 | +0.0017 | 11/20 | 1 |
| LODA-IPW (proposed) | 0.0959 ± 0.0252 | 20 |  |  |  |
| LODA-X-IPW (proposed, covariate delay) | 0.0948 ± 0.0259 | 20 | +0.0011 | 11/20 | 1 |
| Oracle e + IPW (upper ref.) | 0.0952 ± 0.0254 | 20 | +0.0007 | 9/20 | 0.76 (unadj.) |

## test_new_r1

### c = 0.3 (20 scenarios)

| method | mean ± sd | n | LODA-IPW − method | LODA-IPW wins | p (Holm) |
|---|---|---|---|---|---|
| Naive PU (LightGBM) | 0.0874 ± 0.0353 | 20 | +0.0501 | 20/20 | 2.3e-05 |
| BaggingPU | 0.0966 ± 0.0356 | 20 | +0.0409 | 19/20 | 3.8e-05 |
| nnPU (MLP, true prior) | 0.1107 ± 0.0395 | 20 | +0.0268 | 18/20 | 0.00017 |
| SCAR-EM | 0.1222 ± 0.0467 | 20 | +0.0152 | 19/20 | 0.0015 |
| SIGN-nnPU (graph PU) | 0.1058 ± 0.0332 | 20 | +0.0317 | 18/20 | 0.0015 |
| PU-GNN (Choi et al., GATv2 + nnPU) | 0.0885 ± 0.0415 | 12 | +0.0412 | 9/12 | 0.034 |
| SAR-EM (Bekker et al.) | 0.1257 ± 0.0416 | 20 | +0.0118 | 18/20 | 0.009 |
| DFM (Chapelle 2014) | 0.1322 ± 0.0444 | 20 | +0.0053 | 17/20 | 0.046 |
| DLA-DF (observed clock) | 0.1015 ± 0.0415 | 20 | +0.0360 | 20/20 | 2.3e-05 |
| Observed clock EM | 0.1342 ± 0.0404 | 20 | +0.0033 | 12/20 | 0.13 |
| LODA (no IPW) | 0.1308 ± 0.0412 | 20 | +0.0067 | 17/20 | 0.034 |
| LODA-IPW (proposed) | 0.1375 ± 0.0424 | 20 |  |  |  |
| LODA-X-IPW (proposed, covariate delay) | 0.1314 ± 0.0444 | 20 | +0.0061 | 15/20 | 0.046 |
| Oracle e + IPW (upper ref.) | 0.1431 ± 0.0444 | 20 | -0.0056 | 5/20 | 0.076 (unadj.) |

### c = 0.1 (20 scenarios)

| method | mean ± sd | n | LODA-IPW − method | LODA-IPW wins | p (Holm) |
|---|---|---|---|---|---|
| Naive PU (LightGBM) | 0.0736 ± 0.0197 | 20 | +0.0384 | 20/20 | 2.3e-05 |
| BaggingPU | 0.0927 ± 0.0220 | 20 | +0.0193 | 15/20 | 0.21 |
| nnPU (MLP, true prior) | 0.0816 ± 0.0292 | 20 | +0.0304 | 17/20 | 0.00048 |
| SCAR-EM | 0.1109 ± 0.0315 | 20 | +0.0010 | 10/20 | 1 |
| SIGN-nnPU (graph PU) | 0.0766 ± 0.0256 | 20 | +0.0354 | 20/20 | 2.3e-05 |
| PU-GNN (Choi et al., GATv2 + nnPU) | 0.0552 ± 0.0358 | 12 | +0.0447 | 8/12 | 0.21 |
| SAR-EM (Bekker et al.) | 0.1123 ± 0.0278 | 20 | -0.0004 | 8/20 | 1 |
| DFM (Chapelle 2014) | 0.1155 ± 0.0264 | 20 | -0.0035 | 8/20 | 1 |
| DLA-DF (observed clock) | 0.0748 ± 0.0224 | 20 | +0.0372 | 19/20 | 0.0012 |
| Observed clock EM | 0.1149 ± 0.0314 | 20 | -0.0029 | 9/20 | 1 |
| LODA (no IPW) | 0.1137 ± 0.0322 | 20 | -0.0017 | 10/20 | 1 |
| LODA-IPW (proposed) | 0.1120 ± 0.0287 | 20 |  |  |  |
| LODA-X-IPW (proposed, covariate delay) | 0.1087 ± 0.0329 | 20 | +0.0033 | 8/20 | 1 |
| Oracle e + IPW (upper ref.) | 0.1101 ± 0.0322 | 20 | +0.0019 | 11/20 | 0.71 (unadj.) |

## hidden_auprc

### c = 0.3 (20 scenarios)

| method | mean ± sd | n | LODA-IPW − method | LODA-IPW wins | p (Holm) |
|---|---|---|---|---|---|
| Naive PU (LightGBM) | 0.0600 ± 0.0094 | 20 | +0.0739 | 20/20 | 2.3e-05 |
| BaggingPU | 0.0984 ± 0.0144 | 20 | +0.0356 | 20/20 | 2.3e-05 |
| nnPU (MLP, true prior) | 0.1034 ± 0.0111 | 20 | +0.0306 | 20/20 | 2.3e-05 |
| SCAR-EM | 0.1331 ± 0.0191 | 20 | +0.0009 | 9/20 | 1 |
| SIGN-nnPU (graph PU) | 0.0918 ± 0.0158 | 20 | +0.0422 | 19/20 | 3.1e-05 |
| PU-GNN (Choi et al., GATv2 + nnPU) | 0.0611 ± 0.0224 | 12 | +0.0740 | 12/12 | 0.0029 |
| SAR-EM (Bekker et al.) | 0.1331 ± 0.0188 | 20 | +0.0009 | 11/20 | 1 |
| DFM (Chapelle 2014) | 0.1244 ± 0.0175 | 20 | +0.0096 | 17/20 | 0.00073 |
| DLA-DF (observed clock) | 0.0839 ± 0.0128 | 20 | +0.0501 | 20/20 | 2.3e-05 |
| Observed clock EM | 0.1344 ± 0.0196 | 20 | -0.0004 | 8/20 | 1 |
| LODA (no IPW) | 0.1325 ± 0.0198 | 20 | +0.0015 | 13/20 | 0.66 |
| LODA-IPW (proposed) | 0.1340 ± 0.0212 | 20 |  |  |  |
| LODA-X-IPW (proposed, covariate delay) | 0.1333 ± 0.0204 | 20 | +0.0007 | 10/20 | 1 |
| Oracle e + IPW (upper ref.) | 0.1281 ± 0.0208 | 20 | +0.0059 | 19/20 | 9.5e-06 (unadj.) |

### c = 0.1 (20 scenarios)

| method | mean ± sd | n | LODA-IPW − method | LODA-IPW wins | p (Holm) |
|---|---|---|---|---|---|
| Naive PU (LightGBM) | 0.0326 ± 0.0052 | 20 | +0.0583 | 20/20 | 2.3e-05 |
| BaggingPU | 0.0668 ± 0.0066 | 20 | +0.0241 | 20/20 | 2.3e-05 |
| nnPU (MLP, true prior) | 0.0779 ± 0.0104 | 20 | +0.0130 | 14/20 | 0.066 |
| SCAR-EM | 0.0923 ± 0.0153 | 20 | -0.0015 | 5/20 | 0.35 |
| SIGN-nnPU (graph PU) | 0.0752 ± 0.0092 | 20 | +0.0156 | 15/20 | 0.0024 |
| PU-GNN (Choi et al., GATv2 + nnPU) | 0.0615 ± 0.0257 | 12 | +0.0269 | 12/12 | 0.0039 |
| SAR-EM (Bekker et al.) | 0.0911 ± 0.0151 | 20 | -0.0003 | 8/20 | 1 |
| DFM (Chapelle 2014) | 0.0870 ± 0.0173 | 20 | +0.0038 | 14/20 | 0.35 |
| DLA-DF (observed clock) | 0.0421 ± 0.0051 | 20 | +0.0487 | 20/20 | 2.3e-05 |
| Observed clock EM | 0.0912 ± 0.0143 | 20 | -0.0003 | 11/20 | 1 |
| LODA (no IPW) | 0.0907 ± 0.0147 | 20 | +0.0001 | 9/20 | 1 |
| LODA-IPW (proposed) | 0.0909 ± 0.0139 | 20 |  |  |  |
| LODA-X-IPW (proposed, covariate delay) | 0.0906 ± 0.0152 | 20 | +0.0003 | 11/20 | 1 |
| Oracle e + IPW (upper ref.) | 0.0910 ± 0.0148 | 20 | -0.0002 | 9/20 | 0.9 (unadj.) |
