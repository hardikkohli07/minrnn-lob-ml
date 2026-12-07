# Post-training decision-boundary optimisation (corrected protocol, k = 10, seed 0)

Offsets chosen on validation (day 7) only; test (days 8-10) scored once per chosen setting.

Training prior (up/stat/down): [0.1949, 0.6097, 0.1954]; Menon offset -log(pi) = [1.635, 0.495, 1.633]

| Model / rule | b (up, stat, down) | Val macro-F1 | Val MCC | Test acc | Test macro-F1 | Test MCC | Test F1 up/stat/down | Test share stationary |
|---|---|---|---|---|---|---|---|---|
| minlstm_no_mlp argmax | (0, 0, 0) | 0.4055 | 0.1638 | 0.6971 | 0.4131 | 0.1815 | 0.198/0.825/0.216 | 0.878 |
| minlstm_no_mlp menon_tau1 | τ=1.00 → (+1.64, +0.49, +1.63) | 0.4417 | 0.1948 | 0.5560 | 0.4474 | 0.2165 | 0.315/0.702/0.325 | 0.527 |
| minlstm_no_mlp menon_tau_tuned | τ=0.60 → (+0.98, +0.30, +0.98) | 0.4558 | 0.1967 | 0.6351 | 0.4605 | 0.2184 | 0.293/0.779/0.309 | 0.689 |
| minlstm_no_mlp free_bias | (+0.65, 0, +0.65) | 0.4557 | 0.1964 | 0.6402 | 0.4603 | 0.2184 | 0.290/0.784/0.307 | 0.701 |
| mingru_no_mlp argmax | (0, 0, 0) | 0.3970 | 0.1710 | 0.7103 | 0.4094 | 0.2032 | 0.158/0.836/0.235 | 0.899 |
| mingru_no_mlp menon_tau1 | τ=1.00 → (+1.64, +0.49, +1.63) | 0.4374 | 0.1996 | 0.5669 | 0.4607 | 0.2474 | 0.318/0.712/0.352 | 0.517 |
| mingru_no_mlp menon_tau_tuned | τ=0.55 → (+0.90, +0.27, +0.90) | 0.4619 | 0.2108 | 0.6614 | 0.4736 | 0.2495 | 0.279/0.802/0.340 | 0.718 |
| mingru_no_mlp free_bias | (+0.75, 0, +0.60) | 0.4640 | 0.2112 | 0.6558 | 0.4775 | 0.2497 | 0.309/0.797/0.327 | 0.703 |
| persistence (reference) | – | 0.4608 | 0.2432 | 0.7198 | 0.4895 | 0.3000 | 0.315/0.846/0.307 | 0.820 |

Cross-fitting on validation stocks (fit on 3 stocks / score on 2, and reverse):

- minlstm_no_mlp menon_tau_tuned: held-out macro-F1 0.4465 (argmax 0.3714), 0.4326 (argmax 0.4107)
- minlstm_no_mlp free_bias: held-out macro-F1 0.4468 (argmax 0.3714), 0.4326 (argmax 0.4107)
- mingru_no_mlp menon_tau_tuned: held-out macro-F1 0.4435 (argmax 0.3640), 0.4429 (argmax 0.4021)
- mingru_no_mlp free_bias: held-out macro-F1 0.4417 (argmax 0.3640), 0.4487 (argmax 0.4021)

## minlstm_no_mlp, free-bias rule, test per-class
| class | precision | recall | F1 |
|---|---|---|---|
| up | 0.2979 | 0.2833 | 0.2904 |
| stationary | 0.7876 | 0.7794 | 0.7835 |
| down | 0.2924 | 0.3229 | 0.3069 |

Confusion (rows true up/stat/down, cols predicted): `[[5884, 10770, 4112], [10410, 76126, 11134], [3460, 9755, 6301]]`

## mingru_no_mlp, free-bias rule, test per-class
| class | precision | recall | F1 |
|---|---|---|---|
| up | 0.3185 | 0.2995 | 0.3087 |
| stationary | 0.7992 | 0.7941 | 0.7966 |
| down | 0.3130 | 0.3429 | 0.3273 |

Confusion (rows true up/stat/down, cols predicted): `[[6219, 10175, 4372], [9801, 77556, 10313], [3507, 9317, 6692]]`
