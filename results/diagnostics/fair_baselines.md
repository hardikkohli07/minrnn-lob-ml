# Fair comparison: identical cross-fitted decision-threshold optimisation (validation day 7)

36,801 validation windows (forward labels, h = 10); class mix {'up': 0.1296, 'stationary': 0.7433, 'down': 0.127}.
Offsets fitted on 3 stocks, applied to the other 2 (both ways), held-out predictions pooled.

## Decision-threshold optimisation (cross-fitted)

| predictor | argmax F1 / MCC | thr-opt acc | thr-opt macro-F1 | thr-opt MCC | F1 up/stat/down | P up/stat/down | R up/stat/down | predicted u/s/d | offsets (b_up, b_down) per fold |
|---|---|---|---|---|---|---|---|---|---|
| minGRU_ce | 0.290 / 0.033 | 0.605 | 0.4345 | 0.1507 | 0.276/0.741/0.286 | 0.252/0.786/0.244 | 0.305/0.701/0.346 | 0.16/0.66/0.18 | (+1.30, +1.20); (+1.20, +1.25) |
| minGRU_ce_isqrt | 0.419 / 0.131 | 0.618 | 0.4395 | 0.1586 | 0.292/0.754/0.273 | 0.254/0.788/0.256 | 0.343/0.722/0.291 | 0.18/0.68/0.14 | (+0.20, +0.20); (+0.45, +0.25) |
| minGRU_ce_inv | 0.379 / 0.161 | 0.617 | 0.4363 | 0.1520 | 0.284/0.752/0.272 | 0.256/0.786/0.248 | 0.319/0.722/0.303 | 0.16/0.68/0.16 | (-0.55, -0.75); (-0.40, -0.45) |
| minGRU_logit_adjusted | 0.393 / 0.161 | 0.628 | 0.4426 | 0.1601 | 0.291/0.761/0.276 | 0.268/0.787/0.256 | 0.318/0.738/0.299 | 0.15/0.70/0.15 | (-0.50, -0.50); (-0.40, -0.45) |
| GBT_balanced | 0.391 / 0.171 | 0.624 | 0.4433 | 0.1716 | 0.278/0.761/0.290 | 0.244/0.797/0.270 | 0.323/0.729/0.315 | 0.17/0.68/0.15 | (-0.60, -0.55); (-0.30, -0.50) |
| GBT_unweighted | 0.305 / 0.064 | 0.625 | 0.4418 | 0.1693 | 0.279/0.763/0.284 | 0.242/0.795/0.272 | 0.328/0.733/0.297 | 0.18/0.69/0.14 | (+1.20, +1.25); (+1.55, +1.25) |
| Markov2 | 0.284 / 0.000 | 0.609 | 0.4091 | 0.1190 | 0.233/0.754/0.240 | 0.204/0.780/0.237 | 0.272/0.730/0.243 | 0.17/0.70/0.13 | (+1.30, +1.25); (+1.60, +1.25) |

Confusion matrices after threshold optimisation (rows true up/stat/down, cols predicted):

- minGRU_ce: `[[1455, 2643, 673], [3825, 19177, 4354], [492, 2563, 1619]]`
- minGRU_ce_isqrt: `[[1638, 2578, 555], [4210, 19743, 3403], [593, 2719, 1362]]`
- minGRU_ce_inv: `[[1523, 2634, 614], [3923, 19752, 3681], [502, 2758, 1414]]`
- minGRU_logit_adjusted: `[[1519, 2676, 576], [3679, 20182, 3495], [474, 2802, 1398]]`
- GBT_balanced: `[[1540, 2605, 626], [4051, 19946, 3359], [714, 2489, 1471]]`
- GBT_unweighted: `[[1567, 2619, 585], [4162, 20057, 3137], [746, 2540, 1388]]`
- Markov2: `[[1299, 2891, 581], [4300, 19977, 3079], [780, 2757, 1137]]`

## Probability calibration (temperature scaling, cross-fitted) — separate from thresholds

| predictor | NLL raw → TS | Brier raw → TS | ECE raw → TS | T per fold | argmax unchanged |
|---|---|---|---|---|---|
| minGRU_ce | 0.7043 → 0.7069 | 0.3973 → 0.3990 | 0.0191 → 0.0230 | 1.11, 0.99 | True |
| minGRU_ce_isqrt | 0.7772 → 0.7686 | 0.4552 → 0.4472 | 0.0814 → 0.0395 | 0.83, 0.72 | True |
| minGRU_ce_inv | 0.9997 → 1.0249 | 0.6189 → 0.6282 | 0.1107 → 0.0534 | 2.02, 0.96 | True |
| minGRU_logit_adjusted | 0.9796 → 1.0035 | 0.6007 → 0.6137 | 0.0682 → 0.0443 | 1.52, 0.82 | True |
| GBT_balanced | 1.0275 → 1.0583 | 0.6307 → 0.6484 | 0.0471 → 0.1304 | 1.95, 0.81 | True |
| GBT_unweighted | 0.6989 → 0.7060 | 0.3937 → 0.3970 | 0.0161 → 0.0121 | 1.15, 0.95 | True |
| Markov2 | 0.7329 → 0.7479 | 0.4070 → 0.4149 | 0.0111 → 0.0664 | 1.20, 0.92 | True |
