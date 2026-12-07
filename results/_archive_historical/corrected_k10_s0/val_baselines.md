# Validation baselines, corrected protocol, horizon 10

Validation windows: 36,801. Class mix (up/stationary/down): up 0.2097, stationary 0.5837, down 0.2066

| Predictor (validation, day 7) | Accuracy | Macro-F1 | MCC | Up/Down mean F1 | Share predicted stationary |
|---|---|---|---|---|---|
| majority_class (train majority = stationary) | 0.5837 | 0.2457 | 0.0000 | 0.0000 | 1.000 |
| uniform_random | 0.3329 ± 0.0022 | 0.3120 ± 0.0022 | – | – | – |
| class_prior_random (train prior) | 0.4372 ± 0.0023 | 0.3332 ± 0.0023 | – | – | – |
| persistence_last_row_move (t-1 -> t; no move = stationary) | 0.6059 | 0.4608 | 0.2432 | 0.3144 | 0.744 |
| persistence_last_nonzero_move_in_window | 0.2296 | 0.2172 | 0.0378 | 0.3207 | 0.003 |
| logistic_regression (20 past mid returns + imbalance L1/3/5/10 + spread) | 0.5874 | 0.2728 | 0.0737 | 0.0394 | 0.982 |
| logistic_regression_class_balanced | 0.3677 | 0.3662 | 0.1091 | 0.3601 | 0.247 |
| **minlstm_no_mlp** (best-val checkpoint, epoch 6) | 0.5938 | 0.3930 | 0.1739 | 0.2173 | 0.843 |
| **mingru_no_mlp** (best-val checkpoint, epoch 6) | 0.5910 | 0.3807 | 0.1616 | 0.1996 | 0.854 |

## minlstm_no_mlp
| class | precision | recall | F1 | support |
|---|---|---|---|---|
| up | 0.4305 | 0.1200 | 0.1877 | 7716 |
| stationary | 0.6299 | 0.9097 | 0.7444 | 21481 |
| down | 0.3822 | 0.1824 | 0.2470 | 7604 |

Confusion (rows true up/stat/down, cols predicted): `[[926, 5779, 1011], [709, 19541, 1231], [516, 5701, 1387]]`

## mingru_no_mlp
| class | precision | recall | F1 | support |
|---|---|---|---|---|
| up | 0.4231 | 0.1006 | 0.1625 | 7716 |
| stationary | 0.6255 | 0.9150 | 0.7430 | 21481 |
| down | 0.3723 | 0.1735 | 0.2367 | 7604 |

Confusion (rows true up/stat/down, cols predicted): `[[776, 5952, 988], [590, 19655, 1236], [468, 5817, 1319]]`

## logistic_regression
| class | precision | recall | F1 | support |
|---|---|---|---|---|
| up | 0.4619 | 0.0141 | 0.0274 | 7716 |
| stationary | 0.5897 | 0.9916 | 0.7396 | 21481 |
| down | 0.4673 | 0.0272 | 0.0514 | 7604 |

Confusion (rows true up/stat/down, cols predicted): `[[109, 7497, 110], [54, 21301, 126], [73, 7324, 207]]`

