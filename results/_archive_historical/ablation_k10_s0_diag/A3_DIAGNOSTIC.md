# A3 convergence diagnostic (no MLP, no Conv4) — FI-2010, k = 10, seed 0

**Purpose:** find out whether A3's large gap in the main ablation (val F1 55.01% vs 61.79% for A0) was
caused by premature early stopping. **This is a diagnostic, not a fair comparison against A0.** D2 uses
twice the training budget and a different LR schedule. Single seed; no significance claimed.

## Results

| Run | Max epochs | Patience | Min epochs | LR schedule | Best val F1 (epoch) | Epochs run | Test F1 | Test acc | MCC | Train time |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| A0 full (main ablation) | 20 | 5 | – | 20-epoch | 61.79% (11) | 16 | 69.59% | 81.22% | 0.5598 | 37 min |
| A3 original (main ablation) | 20 | 5 | – | 20-epoch | 55.01% (4) | 9 | 64.90% | 78.53% | 0.4901 | 19 min |
| **D1** A3, early stop disabled | 20 | (5) | 20 | 20-epoch (identical) | 59.94% (15) | 20 | 68.40% | 80.53% | 0.5408 | 41 min |
| **D2** A3, requested budget | 40 | 12 | 20 | 40-epoch (stretched) | **61.57% (27)** | 39 | 68.88% | 80.16% | 0.5428 | 78 min |

For reference, A1 (no MLP) reached 61.73% val / 69.52% test, and A2 (no Conv4) reached 61.56% / 69.29%,
both under the original 20-epoch protocol.

## Learning-rate scheduler

`train.py` uses AdamW with a LambdaLR schedule: linear warm-up over the first 10% of
`epochs × steps_per_epoch` steps, then a cosine decay to 0 at the last step. There are 796 steps per
epoch. **The schedule depends on the maximum epoch count**, so raising it to 40 changes the LR from the
very first step:

| End of epoch | 1 | 2 | 4 | 9 | 15 | 20 | 30 | 40 |
|---|---|---|---|---|---|---|---|---|
| 20-epoch schedule | 5.0e-4 | 1.0e-3 | 9.7e-4 | 6.7e-4 | 1.8e-4 | 0 | – | – |
| 40-epoch schedule | 2.5e-4 | 5.0e-4 | 1.0e-3 | 9.5e-4 | 7.9e-4 | 5.9e-4 | 1.8e-4 | 0 |

So D2's epochs cannot be compared one-to-one with the original run (warm-up lasts 4 epochs instead of 2,
and the LR stays high for longer). D1 was added as a control because it keeps the original schedule
exactly and only removes early stopping. D1 reproduced the original A3 run's printed losses and F1
exactly for epochs 1–9 (MPS training is deterministic here), so its epochs 10–20 show what the original
run would have done had it not stopped. The per-epoch LR is logged in each JSON `history` and matches
the formula.

## Interpretation

1. **Premature stopping caused most of the original gap.** On the identical schedule, A3 kept improving
   after epoch 9 and reached 59.94% (D1). That recovers 4.9 of the 6.8 points between A3 and A0.
   Patience 5 expired because epoch 6 missed the epoch-4 best by only 0.05 points.
2. **With more budget, A3 reaches the 61–62% band.** D2 reached 61.57% val F1 at epoch 27, 0.22 points
   below A0 and level with A2. That is evidence that the original gap was mostly a convergence and
   stopping artefact, not a capacity limit.
3. **A3 converges more slowly.** Under the original 20-epoch budget it plateaus at about 60% while A0,
   A1 and A2 reach about 61.6–61.8%. That roughly 1.8-point shortfall is close to the epoch-to-epoch
   noise of about 1–2 points, so one seed cannot tell whether it is real. Removing *both* components
   appears to cost training efficiency (about twice the epochs) more than final accuracy.
4. **Test F1** for D1 and D2 (68.40% and 68.88%) stays 0.7–1.2 points below A0 and A1. That is reported
   for transparency only and was not used to select anything.

**Implication for the architecture choice:** A1 (no MLP, keep Conv4) is still the preferred simplified
model. It matches A0 under the unchanged protocol and budget. A3 is a plausible alternative if a longer
training budget is acceptable, but it would need a protocol change (longer schedule and patience)
applied to all variants, plus multiple seeds, before it could be compared fairly.

## Files (`results/ablation_k10_s0_diag/`)

- `D1_A3_e20_nostop.{json,pt,log}`, `D2_A3_e40_p12_min20.{json,pt,log}`: full history (including lr),
  test confusion matrix and checkpoints (model_state, config, mu/sd, val_f1, epoch).
- `a3_convergence.png`: val F1, val loss and LR schedule per epoch.
- `commands.txt`, `driver.log`: exact commands.

## Code changes

None to existing files. Added:

- `scripts/ablation/train_diag.py`: a copy of `train.py` with an opt-in `--min-epochs` flag (default 0
  gives train.py's behaviour), per-epoch LR logging and a `sys.path` fix.
- `scripts/ablation/run_diag.sh`: the driver for D1 and D2.

Diff against `train.py`: 5 hunks, all listed in the file's docstring.
