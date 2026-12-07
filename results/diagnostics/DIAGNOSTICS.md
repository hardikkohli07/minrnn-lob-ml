# Diagnostic phase: labels, baselines, prediction analysis, training and feature plans

Date: 2026-12-06. Validation (day 7) only. No test evaluation and no training in this phase.
Protocol throughout: train days 1–6, validation day 7, windows inside stock×day segments, conservative
purge (`days6_7_8-10`). Earlier results (`results/data_audit`, `results/corrected_k10_s0`, all
historical folders) are untouched.

## Task 1: labels and inexpensive baselines

### Forward-looking labels (`--label-alignment forward`, `minrnn/protocols.py`)
- l_t = mean(mid[t+1..t+k]) / mid[t] − 1, with k = 1/2/5/10 stored rows for horizons 10/20/50/100 (one row =
  10 events). This is the paper's Eq. 8 applied to stored rows.
- Returns are computed inside each stock×day segment only. A window is eligible only if t + k is inside its
  segment, and the conservative purge (10k rows) is applied on top.
- The threshold θ is fitted on training windows only. It is the training quantile of |l_t| that would
  reproduce the shipped training stationary share. For h = 10/20/50 that quantile is 0 (more than that share
  of training rows have no mid change), so θ = 0 and "stationary" means no mid change. For h = 100,
  θ = 1.46e-5.
- The realigned protocol is unchanged and still selectable.
- Verification:
  - Unit tests check that the support is exactly rows t..t+k inside the segment, and that θ does not move
    when validation or test data are perturbed (26/26 tests pass).
  - Validation label agreement between realigned and forward labels: 0.827 / 0.859 / 0.911 / 0.938 at
    h = 10 / 20 / 50 / 100.
  - Eligible windows are identical across the two protocols at every horizon.

### Baselines (validation macro-F1 / MCC; full table in `baselines.md`, `baselines.csv`)

| h | labels | majority | persistence | Markov-2 (prior-corrected) | balanced LR | small balanced GBT |
|---|---|---|---|---|---|---|
| 10 | realigned | 0.246 / 0 | 0.463 / 0.246 | 0.463 / 0.217 | 0.366 / 0.109 | **0.487 / 0.252** |
| 10 | forward | 0.284 / 0 | 0.338 / 0.049 | 0.400 / 0.124 | 0.305 / 0.104 | **0.391 / 0.171** |
| 20 | realigned | 0.213 / 0 | 0.407 / 0.187 | 0.441 / 0.185 | 0.384 / 0.114 | **0.487 / 0.241** |
| 20 | forward | 0.244 / 0 | 0.331 / 0.051 | 0.422 / 0.139 | 0.370 / 0.129 | **0.455 / 0.213** |
| 50 | realigned | 0.176 / 0 | 0.326 / 0.120 | 0.386 / 0.136 | 0.409 / 0.141 | **0.507 / 0.258** |
| 50 | forward | 0.158 / 0 | 0.288 / 0.052 | 0.382 / 0.121 | 0.418 / 0.153 | **0.507 / 0.260** |
| 100 | realigned | 0.196 / 0 | 0.269 / 0.090 | 0.350 / 0.125 | 0.421 / 0.168 | **0.511 / 0.261** |
| 100 | forward | 0.196 / 0 | 0.245 / 0.050 | 0.337 / 0.103 | 0.421 / 0.167 | **0.512 / 0.265** |

**Persistence does not survive strictly forward labels.** At h = 10 its MCC falls from 0.246 to 0.049, and at
every horizon it is close to 0.05. Under realigned labels persistence was exploiting the remaining overlap
between the shipped label and the move into row t: the shipped labels match a clean forward rule on only
83% of rows at h = 10. At h = 50–100 the two label sets agree on 91–94% of rows, and every learned baseline
scores the same under both. The small GBT on 25 causal features is the strongest inexpensive baseline at
every horizon.

## Task 2: analysis of existing predictions (realigned labels, h = 10; `predictions_analysis.md`, `pr_curves.png`)

- **Conditional on the last move:**
  - After an up-move, the true label is up 41%, stationary 32%, down 27% (after a down-move it mirrors this):
    real short-term momentum under these labels.
  - Within each condition, persistence has MCC 0 by construction. The models still separate classes
    (minGRU-adjusted MCC 0.065 after an up-move and 0.166 after no move), so they use more than the last move.
- **Persistence right vs wrong:** where persistence is wrong, adjusted minGRU is right 28% of the time.
  On true up/down moves, it is right where persistence is wrong 3,445 times, and wrong where persistence is
  right 1,743 times.
- **Complementarity:** a class-balanced LR stack, cross-fitted over validation stocks so that it is not
  in-sample, gives these macro-F1 scores:

  | Stack | Macro-F1 |
  |---|---|
  | Persistence | 0.463 |
  | minGRU | 0.448 |
  | minGRU + minLSTM | 0.452 |
  | **minGRU + persistence** | **0.484** |
  | All | 0.487 |

  The recurrent models carry information that persistence lacks. The two recurrent models largely overlap
  with each other.
- **Directional PR:** minGRU average precision is 0.341 for up and 0.329 for down, against base rates of
  0.210 and 0.207. minLSTM is about 0.01 lower. Persistence sits at roughly precision 0.41 / recall 0.25,
  which is on or slightly above the model curves at that recall.
- **Up↔Down confusion:** adjusted minGRU calls 1,766 true up-moves "down" (2,807 correct) and 1,652 true
  down-moves "up" (2,824 correct). Sign errors are about 60% as frequent as correct sign calls, against 60%
  and 67% for persistence. The models detect that a move is coming better than they detect its direction.
- **Per stock:** adjusted minGRU MCC is 0.08–0.20 across the five validation stocks, and persistence is
  0.19–0.26. Stock 0 (smallest, n = 2,692) is the weakest for the models.

## Task 3: class-weighted training (prepared, not launched)

`train.py` has new flags: `--loss {ce, ce_isqrt, ce_inv, logit_adjusted}`, `--la-tau`, `--no-test` and
`--label-alignment forward`. Defaults reproduce earlier behaviour.

- Class weights w_c ∝ n_c^−½ or n_c^−1 are computed from training windows only and normalised to mean 1.
- `logit_adjusted` is Menon et al. (ICLR 2021) training-time loss: CE on z_c + τ·log π_c, with plain z at
  inference.
- Checkpoint selection stays on validation macro-F1 with argmax.
- Calibrated rules are compared separately on validation by `scripts/diagnostics/decision_rules.py`:
  argmax, Menon τ = 1, and offsets cross-fitted over validation stocks.
- Launcher: `LABELS=<realigned|forward> scripts/diagnostics/class_weight_runs.sh`. It runs four runs at
  about 55 minutes each, with all other hyperparameters identical to `results/corrected_k10_s0/mingru_no_mlp`.

## Task 4: feature engineering and evaluation protocol
See `FEATURES_AND_EVAL_PROPOSAL.md`.

## Files
`scripts/diagnostics/baselines.py`, `analyse_predictions.py`, `decision_rules.py`, `class_weight_runs.sh`;
`minrnn/protocols.py` (forward labels); `train.py` (loss options, `--no-test`);
`tests/test_data_audit.py` (26 tests). Outputs are in `results/diagnostics/`.
