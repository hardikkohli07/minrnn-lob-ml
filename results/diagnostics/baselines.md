# Baselines, validation day 7 (train days 1-6), realigned vs forward labels

| h | labels | predictor | acc | macro-F1 | MCC | F1 up/stat/down | U→D | D→U | share stat |
|---|---|---|---|---|---|---|---|---|---|
| 10 | realigned | majority | 0.584 | 0.246 | 0.000 | 0.00/0.74/0.00 | 0 | 0 | 1.00 |
| 10 | realigned | persistence | 0.607 | 0.463 | 0.246 | 0.31/0.75/0.32 | 1175 | 1315 | 0.74 |
| 10 | realigned | markov2_argmax | 0.607 | 0.463 | 0.246 | 0.31/0.75/0.32 | 1175 | 1315 | 0.74 |
| 10 | realigned | markov2_prior_corrected | 0.548 | 0.463 | 0.217 | 0.35/0.70/0.35 | 1735 | 1908 | 0.57 |
| 10 | realigned | logreg_balanced | 0.368 | 0.366 | 0.109 | 0.36/0.38/0.36 | 2247 | 2022 | 0.25 |
| 10 | realigned | gbt_balanced_small | 0.540 | 0.487 | 0.252 | 0.40/0.67/0.40 | 1990 | 1843 | 0.48 |
| 10 | forward | majority | 0.743 | 0.284 | 0.000 | 0.00/0.85/0.00 | 0 | 0 | 1.00 |
| 10 | forward | persistence | 0.605 | 0.338 | 0.049 | 0.12/0.77/0.12 | 988 | 1137 | 0.74 |
| 10 | forward | markov2_argmax | 0.743 | 0.284 | 0.000 | 0.00/0.85/0.00 | 0 | 0 | 1.00 |
| 10 | forward | markov2_prior_corrected | 0.542 | 0.400 | 0.124 | 0.25/0.69/0.26 | 948 | 938 | 0.57 |
| 10 | forward | logreg_balanced | 0.317 | 0.305 | 0.104 | 0.28/0.36/0.28 | 1314 | 1079 | 0.22 |
| 10 | forward | gbt_balanced_small | 0.450 | 0.391 | 0.171 | 0.30/0.56/0.31 | 1247 | 1016 | 0.38 |
| 20 | realigned | majority | 0.470 | 0.213 | 0.000 | 0.00/0.64/0.00 | 0 | 0 | 1.00 |
| 20 | realigned | persistence | 0.514 | 0.407 | 0.187 | 0.27/0.67/0.28 | 1503 | 1592 | 0.74 |
| 20 | realigned | markov2_argmax | 0.518 | 0.414 | 0.195 | 0.29/0.67/0.29 | 1373 | 1569 | 0.74 |
| 20 | realigned | markov2_prior_corrected | 0.495 | 0.441 | 0.185 | 0.35/0.63/0.34 | 2131 | 2373 | 0.57 |
| 20 | realigned | logreg_balanced | 0.383 | 0.384 | 0.114 | 0.42/0.33/0.41 | 2962 | 2621 | 0.22 |
| 20 | realigned | gbt_balanced_small | 0.503 | 0.487 | 0.241 | 0.44/0.59/0.43 | 2715 | 2549 | 0.40 |
| 20 | forward | majority | 0.578 | 0.244 | 0.000 | 0.00/0.73/0.00 | 0 | 0 | 1.00 |
| 20 | forward | persistence | 0.508 | 0.331 | 0.051 | 0.15/0.69/0.15 | 1529 | 1630 | 0.74 |
| 20 | forward | markov2_argmax | 0.581 | 0.281 | 0.073 | 0.00/0.73/0.11 | 154 | 0 | 0.97 |
| 20 | forward | markov2_prior_corrected | 0.502 | 0.422 | 0.139 | 0.31/0.64/0.32 | 1558 | 1600 | 0.57 |
| 20 | forward | logreg_balanced | 0.367 | 0.370 | 0.129 | 0.39/0.34/0.38 | 2254 | 1814 | 0.21 |
| 20 | forward | gbt_balanced_small | 0.473 | 0.455 | 0.213 | 0.41/0.54/0.41 | 2049 | 1752 | 0.35 |
| 50 | realigned | majority | 0.359 | 0.176 | 0.000 | 0.53/0.00/0.00 | 0 | 12775 | 0.00 |
| 50 | realigned | persistence | 0.371 | 0.326 | 0.120 | 0.24/0.49/0.25 | 1821 | 1924 | 0.74 |
| 50 | realigned | markov2_argmax | 0.403 | 0.386 | 0.136 | 0.33/0.50/0.33 | 2891 | 3005 | 0.57 |
| 50 | realigned | markov2_prior_corrected | 0.403 | 0.386 | 0.136 | 0.33/0.50/0.33 | 2891 | 3005 | 0.57 |
| 50 | realigned | logreg_balanced | 0.434 | 0.409 | 0.141 | 0.50/0.24/0.49 | 4009 | 3562 | 0.18 |
| 50 | realigned | gbt_balanced_small | 0.507 | 0.507 | 0.258 | 0.50/0.51/0.51 | 3846 | 3571 | 0.30 |
| 50 | forward | majority | 0.311 | 0.158 | 0.000 | 0.00/0.47/0.00 | 0 | 0 | 1.00 |
| 50 | forward | persistence | 0.347 | 0.288 | 0.052 | 0.18/0.49/0.19 | 2138 | 2204 | 0.74 |
| 50 | forward | markov2_argmax | 0.401 | 0.382 | 0.121 | 0.32/0.50/0.33 | 2874 | 2794 | 0.57 |
| 50 | forward | markov2_prior_corrected | 0.401 | 0.382 | 0.121 | 0.32/0.50/0.33 | 2874 | 2794 | 0.57 |
| 50 | forward | logreg_balanced | 0.437 | 0.418 | 0.153 | 0.49/0.26/0.50 | 3846 | 3227 | 0.19 |
| 50 | forward | gbt_balanced_small | 0.507 | 0.507 | 0.260 | 0.51/0.50/0.51 | 3709 | 3226 | 0.30 |
| 100 | realigned | majority | 0.417 | 0.196 | 0.000 | 0.59/0.00/0.00 | 0 | 14880 | 0.00 |
| 100 | realigned | persistence | 0.282 | 0.269 | 0.090 | 0.24/0.34/0.24 | 1980 | 2037 | 0.74 |
| 100 | realigned | markov2_argmax | 0.437 | 0.296 | 0.047 | 0.55/0.00/0.34 | 3096 | 11058 | 0.00 |
| 100 | realigned | markov2_prior_corrected | 0.351 | 0.350 | 0.125 | 0.35/0.36/0.34 | 3096 | 3235 | 0.57 |
| 100 | realigned | logreg_balanced | 0.478 | 0.421 | 0.168 | 0.54/0.19/0.53 | 4635 | 4292 | 0.17 |
| 100 | realigned | gbt_balanced_small | 0.522 | 0.511 | 0.261 | 0.54/0.45/0.54 | 4514 | 4548 | 0.24 |
| 100 | forward | majority | 0.417 | 0.196 | 0.000 | 0.59/0.00/0.00 | 0 | 14880 | 0.00 |
| 100 | forward | persistence | 0.261 | 0.245 | 0.050 | 0.20/0.33/0.20 | 2253 | 2332 | 0.74 |
| 100 | forward | markov2_argmax | 0.427 | 0.288 | 0.025 | 0.54/0.00/0.32 | 3269 | 11253 | 0.00 |
| 100 | forward | markov2_prior_corrected | 0.338 | 0.337 | 0.103 | 0.33/0.36/0.32 | 3269 | 3431 | 0.57 |
| 100 | forward | logreg_balanced | 0.477 | 0.421 | 0.167 | 0.54/0.19/0.54 | 4683 | 4265 | 0.17 |
| 100 | forward | gbt_balanced_small | 0.524 | 0.512 | 0.265 | 0.54/0.45/0.54 | 4467 | 4362 | 0.25 |

Label agreement realigned vs forward (validation): h=10: 0.827, h=20: 0.859, h=50: 0.911, h=100: 0.938
