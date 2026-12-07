# Prediction analysis, validation day 7 (36,801 windows), realigned labels, h = 10

## Conditional on last observed move (row t-1 → t)

| condition | n | label mix u/s/d | mingru_no_mlp_argmax F1/MCC | mingru_no_mlp_adjusted F1/MCC | minlstm_no_mlp_argmax F1/MCC | minlstm_no_mlp_adjusted F1/MCC | persistence F1/MCC |
|---|---|---|---|---|---|---|---|
| last_up | 4797 | [0.407, 0.319, 0.274] | 0.351/0.065 | 0.364/0.065 | 0.355/0.067 | 0.381/0.079 | 0.193/0.000 |
| last_none | 27299 | [0.168, 0.674, 0.158] | 0.352/0.108 | 0.443/0.166 | 0.374/0.115 | 0.430/0.147 | 0.268/0.000 |
| last_down | 4705 | [0.25, 0.33, 0.42] | 0.344/0.053 | 0.346/0.041 | 0.349/0.051 | 0.371/0.064 | 0.197/0.000 |

## Persistence right vs wrong

Persistence accuracy 0.607

| model | acc when pers. right | acc when pers. wrong | only model right | only pers. right | on moves: only model / only pers. |
|---|---|---|---|---|---|
| mingru_no_mlp_argmax | 0.838 | 0.207 | 2992 | 3610 | 1145 / 2615 |
| mingru_no_mlp_adjusted | 0.710 | 0.280 | 4046 | 6480 | 3445 / 1743 |
| minlstm_no_mlp_argmax | 0.810 | 0.229 | 3310 | 4242 | 1457 / 2646 |
| minlstm_no_mlp_adjusted | 0.699 | 0.285 | 4126 | 6731 | 3287 / 1833 |

## Complementarity: balanced LR stacking, cross-fitted over validation stocks

| inputs | macro-F1 | MCC | F1 up | F1 down | U→D | D→U |
|---|---|---|---|---|---|---|
| persistence_only | 0.4625 | 0.2457 | 0.312 | 0.321 | 1175 | 1315 |
| mingru_only | 0.4477 | 0.2066 | 0.386 | 0.375 | 2187 | 2248 |
| minlstm_only | 0.4406 | 0.1973 | 0.380 | 0.373 | 2216 | 2264 |
| mingru+persistence | 0.4843 | 0.2474 | 0.395 | 0.389 | 1863 | 1968 |
| minlstm+persistence | 0.4818 | 0.2429 | 0.391 | 0.379 | 1773 | 1990 |
| mingru+minlstm | 0.4518 | 0.2112 | 0.389 | 0.376 | 2139 | 2243 |
| all | 0.4869 | 0.2525 | 0.399 | 0.394 | 1878 | 2000 |

## Directional precision-recall (see pr_curves.png)

{
 "mingru_no_mlp_up_AP": 0.34066358418851117,
 "minlstm_no_mlp_up_AP": 0.32822255197995814,
 "base_rate_up": 0.20966821553762127,
 "persistence_up_precision_recall": [
  0.406920992286846,
  0.25298081907724207
 ],
 "mingru_no_mlp_down_AP": 0.32896186078449047,
 "minlstm_no_mlp_down_AP": 0.318300091036552,
 "base_rate_down": 0.206624819977718,
 "persistence_down_precision_recall": [
  0.4201912858660999,
  0.2599947396107312
 ]
}

## Sign confusion

| predictor | up correct | up→down | down correct | down→up |
|---|---|---|---|---|
| mingru_no_mlp_argmax | 965 | 1047 | 1494 | 563 |
| mingru_no_mlp_adjusted | 2807 | 1766 | 2824 | 1652 |
| minlstm_no_mlp_argmax | 1394 | 866 | 1346 | 850 |
| minlstm_no_mlp_adjusted | 2719 | 1641 | 2664 | 1625 |
| persistence | 1952 | 1175 | 1977 | 1315 |

## Per stock (validation day 7; stock = order index)

| stock | n | mingru_no_mlp_argmax F1/MCC | mingru_no_mlp_adjusted F1/MCC | minlstm_no_mlp_argmax F1/MCC | minlstm_no_mlp_adjusted F1/MCC | persistence F1/MCC |
|---|---|---|---|---|---|---|
| stock_0 | 2692 | 0.377/0.091 | 0.337/0.081 | 0.400/0.103 | 0.369/0.094 | 0.442/0.202 |
| stock_1 | 6951 | 0.366/0.130 | 0.446/0.168 | 0.386/0.130 | 0.429/0.140 | 0.461/0.228 |
| stock_2 | 6631 | 0.363/0.134 | 0.455/0.187 | 0.380/0.127 | 0.442/0.168 | 0.425/0.191 |
| stock_3 | 7745 | 0.350/0.112 | 0.441/0.171 | 0.387/0.129 | 0.434/0.158 | 0.456/0.241 |
| stock_4 | 12782 | 0.370/0.137 | 0.452/0.200 | 0.362/0.112 | 0.453/0.195 | 0.468/0.255 |
