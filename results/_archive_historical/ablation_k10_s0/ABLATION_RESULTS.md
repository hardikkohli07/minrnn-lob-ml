# minLSTM Conv4 / MLP ablation — FI-2010, k = 10, seed 0

**Status: preliminary.** Single seed, single horizon, historical FI-2010 protocol (which is under a separate
leakage audit). No statistical significance is claimed. Architecture conclusions are drawn from
**validation** macro-F1; test numbers are reported for transparency only.

## 1. Consolidated results

| Architecture | Parameters | Parameter reduction | MACs/window | MAC reduction | Validation F1 | Test F1 | Δ Test F1 (pp) | Accuracy | MCC | Training time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A0 Full minLSTM | 136,707 | 0.00% | 13,414,592 | 0.00% | 61.79% | 69.59% | +0.00 | 81.22% | 0.5598 | 37m 23s † |
| A1 No MLP | 70,275 | 48.59% | 6,860,992 | 48.85% | 61.73% | 69.52% | -0.07 | 81.07% | 0.5573 | 40m 28s |
| A2 No Conv4 | 136,067 | 0.47% | 13,363,392 | 0.38% | 61.56% | 69.29% | -0.30 | 81.12% | 0.5550 | 49m 58s |
| A3 No MLP, no Conv4 | 69,635 | 49.06% | 6,809,792 | 49.24% | 55.01% ‡ | 64.90% | -4.69 | 78.53% | 0.4901 | 18m 57s ‡ |

† A0 is the historical run (`results/main/minlstm_k10_s0.*`), not retrained. Its checkpoint was
re-evaluated in this session and reproduces the stored val F1 and test confusion matrix exactly.
Training times are wall-clock under different (unrecorded) background load, so they are not a
reliable cost comparison (A2 is not intrinsically slower than A0).
‡ A3 early-stopped at epoch 9 with its best checkpoint at epoch 4. See §4, caveat 1.

### Training behaviour

| | Best epoch | Epochs run | Stopped by | Device |
|---|---:|---:|---|---|
| A0 | 11 | 16 | early stopping (patience 5) | mps |
| A1 | 15 | 20 | max epochs (20); patience also ran out on that final epoch | mps |
| A2 | 17 | 20 | max epochs (20) | mps |
| A3 | 4 | 9 | early stopping (patience 5) | mps |

All runs used MPS. The logs show no CPU-fallback warnings. Per-epoch train loss, val loss and val F1 are
stored in each JSON under `history` and plotted in `training_curves.png`.

### Per-class test metrics (precision / recall / F1, %)

| | Up | Stationary | Down |
|---|---|---|---|
| A0 | 69.53 / 52.06 / 59.54 | 84.81 / 92.83 / 88.64 | 68.34 / 54.42 / 60.59 |
| A1 | 67.05 / 54.81 / 60.32 | 84.84 / 92.50 / 88.51 | 69.96 / 52.11 / 59.73 |
| A2 | 71.86 / 50.84 / 59.55 | 84.30 / 93.13 / 88.50 | 67.77 / 53.56 / 59.83 |
| A3 | 62.34 / 48.18 / 54.35 | 82.67 / 91.68 / 86.94 | 64.92 / 45.35 / 53.40 |

Macro precision / recall: A0 74.23 / 66.44, A1 73.95 / 66.47, A2 74.64 / 65.84, A3 69.98 / 61.74.

Test confusion matrices (rows = true up/stat/down, columns = predicted):

- A0 `[[10999, 8728, 1400], [3484, 91536, 3582], [1335, 7672, 10752]]`
- A1 `[[11580, 8319, 1228], [4202, 91206, 3194], [1489, 7974, 10296]]`
- A2 `[[10741, 8961, 1425], [3166, 91828, 3608], [1041, 8135, 10583]]`
- A3 `[[10179, 9720, 1228], [4586, 90403, 3613], [1564, 9235, 8960]]`

### Complexity detail

MAC convention: multiply-accumulates of `nn.Linear` and `nn.Conv1d` only. The count covers one
(1, 100, 40) window exactly as PyTorch runs it, with every per-token layer on all 100 events and the
head once. LayerNorm, GELU, gate and scan element-wise arithmetic, residual adds and biases are excluded.
All counts were checked by hand. For example, A0 = 256,000 (embed) + 2 × [25,600 (conv) + 2,457,600
(minLSTM linear) + 819,200 (down) + 3,276,800 (MLP)] + 192 (head) = 13,414,592.

| | MACs by component (window) | MACs per streamed event | Window MACs if last block's down+MLP run only at t=100 | FP32 | INT16 | INT8 |
|---|---|---:|---:|---:|---:|---:|
| A0 | embed 0.256M, conv 0.051M, minLSTM 4.915M, down 1.638M, MLP 6.554M | 134,336 | 9,359,552 | 534.0 KiB | 267.0 KiB | 133.5 KiB |
| A1 | embed 0.256M, conv 0.051M, minLSTM 4.915M, down 1.638M | 68,800 | 6,049,984 | 274.5 KiB | 137.3 KiB | 68.6 KiB |
| A2 | embed 0.256M, minLSTM 4.915M, down 1.638M, MLP 6.554M | 133,824 | 9,308,352 | 531.5 KiB | 265.8 KiB | 132.9 KiB |
| A3 | embed 0.256M, minLSTM 4.915M, down 1.638M | 68,288 | 5,998,784 | 272.0 KiB | 136.0 KiB | 68.0 KiB |

Storage is parameters × bytes only. It covers no activations, recurrent state, conv shift registers or
the normalisation constants (80 floats).

### Software inference latency (batch size 1, one 100-event window)

PyTorch 2.14.1 on this Mac. 50 warm-up calls, then 500 timed calls (parallel) or 100 (sequential), with
`torch.mps.synchronize()` after every call. **These are software latencies, not FPGA latencies.**

| | CPU parallel (median / p95 ms) | CPU sequential | MPS parallel | MPS sequential |
|---|---|---|---|---|
| A0 | 4.95 / 6.14 | 9.06 / 10.43 | 2.19 / 2.37 | 29.99 / 33.96 |
| A1 | 4.71 / 6.35 | 9.15 / 13.78 | 1.49 / 1.91 | 29.28 / 33.57 |
| A2 | 2.65 / 2.87 | 6.45 / 6.70 | 1.62 / 1.81 | 30.67 / 35.88 |
| A3 | 2.45 / 2.52 | 6.24 / 6.47 | 1.33 / 1.39 | 30.34 / 34.60 |

At batch size 1 these timings reflect framework and kernel-launch overhead more than arithmetic.
Sequential MPS latency (about 30 ms, 200 recurrent steps of tiny kernels) is the same for all variants.
On CPU, removing Conv4 helps more than removing the MLP. A likely explanation (not profiled) is the
per-call overhead of the padded depthwise `Conv1d`, since Conv4 has very few MACs. Do not use these numbers to predict FPGA behaviour.

## 2. Interpretation (validation F1 is the selection metric)

**1. Removing the MLP (A1 vs A0):** −0.06 pp val F1 (−0.07 pp test), with 48.6% fewer parameters and
48.9% fewer MACs. That is well inside A0's own epoch-to-epoch val-F1 fluctuation of about 1–2 pp. On this
seed there is no measurable loss from dropping the MLP.

**2. Removing Conv4 (A2 vs A0):** −0.22 pp val F1 (−0.30 pp test), also within noise. Conv4 is only 640
parameters and 51k MACs per window, so removing it barely changes arithmetic cost. Its hardware value is
in control and buffering simplification, not in MACs (see point 5).

**3. Interaction: inconclusive under this protocol.** If the effects were additive, removing both would cost about −0.28 pp. A3 actually
lost −6.77 pp val F1 (−4.69 pp test). Taken at face value that would be a strong interaction (the network needing at least one of Conv4 or
the MLP), **but the result is confounded** (caveat 1). A3's val F1 peaked noisily at epoch 4 and early
stopping ended the run at epoch 9, while its val loss was still falling (0.772 → 0.733). A1 and A2 were
at a similar val F1 at epoch 4 (55.66% and 54.35%) and kept improving to about 61.6% over epochs 10–17. Part
or all of A3's deficit may come from premature early stopping rather than from capacity. Specifically, A3's epoch-6 val F1 (54.96%) missed its
epoch-4 best (55.01%) by only 0.05 pp, which let patience run out at epoch 9. For comparison, A2 sat at
50.96% and 54.13% at epochs 8 and 9, level with or below A3, before climbing to about 61.5%. One seed
cannot separate a real capacity gap from a stopping artefact.

**4. Best trade-off:** **A1 (no MLP, keep Conv4)**. It matches A0's validation F1 at about half the
parameters and MACs. A3 saves essentially nothing more (another 640 parameters, 51k MACs) and, under this
protocol, lost substantially.

**5. What A1 removes from an FPGA datapath (per block, × 2 blocks):**
- Two dense layers: 64→256 and 256→64, 32,768 MACs per event per block (65,536 MACs per event in total,
  about 49% of streaming compute).
- One GELU over 256 values per event per block, which would otherwise need a LUT or piecewise
  approximation unit.
- The second LayerNorm (norm2), with its mean/variance and reciprocal square root, plus one residual add.
- 66,432 weights and biases: 260 KiB at FP32, 130 KiB at INT16, 65 KiB at INT8. That roughly halves
  weight BRAM.
- A 256-wide intermediate activation buffer.

What stays: input embedding (40→64), LayerNorm, causal Conv4 (4-tap depthwise FIR with a 3 × 64 shift
register per block), the minLSTM fused linear (64→384) with sigmoid, normalisation and scan, the
down-projection (128→64), the final LayerNorm and the head. Removing Conv4 as well would only remove the
FIR, its shift registers and 640 parameters, and on this evidence it is the riskier deletion.

**6. Multi-seed investigation:** Yes. A1 deserves a multi-seed check (for example seeds 0–2 at k=10,
possibly more horizons) before anything is frozen. A3 deserves at least one re-run with the
early-stopping question addressed: more seeds, or the same seed with longer patience reported as a
separate, clearly labelled protocol deviation. That decides whether its gap is real. Neither has been
launched (needs your approval).

## 3. Reproducibility

- All runs used train.py's existing `--no-mlp` / `--no-conv` flags with every other hyperparameter
  identical to A0. Commands are in `commands.txt` and the config is in `experiment_config.json`.
- Training on MPS proved deterministic for this setup. The interrupted first A3 attempt and the rerun
  printed identical losses and F1 for epochs 1–5, and their saved epoch-4 checkpoints are bit-identical
  (`torch.equal` on every tensor, logged in `verification.log`). A2's two attempts also matched for
  epochs 1–9 to printed precision.
- Post-training check: each A1–A3 checkpoint's stored epoch and val F1 match its JSON, and re-evaluating
  it on the test set reproduces the JSON confusion matrix exactly.
- `verification.log` passes all checks: parameter counts match the expected values; conv, mlp and norm2
  parameters are absent from the disabled variants; output shapes are (B, 3); logits and gradients are
  finite on CPU and MPS. Parallel vs sequential logits in eval mode differ by at most 6.8e-15 (CPU
  float64) and 4.4e-6 (MPS float32), and by 1.8e-5 for the trained A0. Data loads as 203,701 / 50,851 /
  139,488 train / val / test windows.

## 4. Caveats and unresolved issues

1. **A3 early stopping.** The best epoch was 4 and the run stopped at 9 with val loss still decreasing.
   Its gap versus A1/A2 is confounded by this (§2.3).
2. **Single seed.** All differences between A0, A1 and A2 are smaller than the epoch-to-epoch noise. No
   significance is claimed.
3. **Data protocol issues found (documented, not changed):**
   - `load_fi2010` passes no segment ids, so 100-event windows straddle stock boundaries (FI-2010
     concatenates 5 stocks per day file), day boundaries and the three test files (CF_7/8/9).
   - The train/val split is a plain 80/20 cut with no gap. The last training labels average mid-prices
     up to k=10 events into the validation period.
   - The loss is plain (unweighted) cross-entropy. There is **no class weighting** in this codebase,
     although the task description mentioned it. The test set is about 71% "stationary".
4. **Training time** is not comparable across rows (different sessions and background load; A0 is a
   historical run).
5. **Interruptions.** A2's first attempt died at epoch 9 (the Mac lost power on battery). A3's first
   attempt was killed after epoch 5 (its controlling session ended). Both were rerun from scratch, and
   the partial logs and checkpoints are kept in `failed_attempts/`.

## 5. Files

`results/ablation_k10_s0/`: `A0_baseline.json` (copy of historical JSON + derived metrics),
`A{1,2,3}_*.json` / `.pt` / `.log`, `ablation_summary.csv`, `ablation_table.md`, `experiment_config.json`
(software versions, hyperparameters, dataset and source SHA-256 hashes), `commands.txt`, `driver.log`,
`verification.log`, `latency.json` / `latency.log`, `training_curves.png`,
`accuracy_complexity_tradeoff.png` (F1, parameter and MAC bar charts plus the val-F1 vs MAC scatter),
`failed_attempts/`.

Checkpoints contain `model_state`, `config` (including use_conv and use_mlp), the normalisation
constants `mu`/`sd`, `label_thr`, plus `val_f1` and `epoch` of the selected checkpoint.

## 6. Repository modifications

No existing file was modified. These were added:

- `scripts/ablation/verify.py`: pre-flight checks.
- `scripts/ablation/macs.py`: MAC counter (forward hooks).
- `scripts/ablation/run_ablation.sh`: sequential driver.
- `scripts/ablation/bench_latency.py`: batch-size-1 latency benchmark.
- `scripts/ablation/analyze.py`: summary, figures and config. It adds an `ablation_extra` key to the
  A1–A3 JSONs and leaves the original keys untouched.
- `results/ablation_k10_s0/`: this directory.
