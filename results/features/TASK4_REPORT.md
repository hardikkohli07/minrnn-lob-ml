# Task 4: feature engineering and controlled architecture comparison (final, validation only)

Common protocol for every row below:
- **Split:** train on days 1–6, validate on day 7. Forward labels at h = 10 (one stored row ahead), with a
  conservative purge.
- **Windows:** windows are built inside exact stock×day segments, so all models see the same 36,801
  validation windows.
- **Training:** seed 0, standard cross-entropy, at most 20 epochs with patience 5. The checkpoint is the one
  with the lowest validation negative log-likelihood (NLL).
- **Decision rule:** per-class offsets are fitted on 3 validation stocks and applied to the other 2 (both
  ways), and the held-out predictions are pooled. This is the same grid and the same folds as Task 3B.
- **Test data:** not touched.

Scripts: `scripts/features/neural_matrix.sh`, `neural_queue.sh`, `queue_p3_p4.sh`, `cheap_classifiers.py`,
`model_costs.py`, `scripts/diagnostics/decision_rules.py`. Raw outputs: `results/features_neural_k10_s0/`
(`decision_rules_val.json`, `model_costs.json`, run JSONs and logs) and `results/features/` (`cheap_h*.csv`,
`CHEAP_CLASSIFIERS.md`, `FEATURES.md`).

## 1. Main results (thresholded = cross-fitted offsets)

| Model | Features | Rows seen | Params | Val NLL | Argmax F1 / MCC | **Thr. macro-F1** | **Thr. MCC** | Acc | F1 up/stat/down | Predicted u/s/d |
|---|---|---|---|---|---|---|---|---|---|---|
| GRU (no MLP) | F3 | 100 | 170,243 | 0.6793 | 0.301 / 0.063 | **0.465** | **0.199** | 0.623 | 0.33/0.75/0.31 | 0.20/0.66/0.15 |
| minGRU (no MLP) | F3 | 100 | 54,531 | **0.6786** | 0.308 / 0.072 | 0.464 | 0.194 | 0.631 | 0.30/0.76/0.33 | 0.15/0.68/0.17 |
| GBT (cheap) | F3 | 100 (summaries) | 3 × 200 trees | 0.6839 | – | 0.463 | 0.194 | – | – | – |
| minGRU | F2 | 100 | 51,459 | 0.6837 | 0.301 / 0.063 | 0.459 | 0.188 | 0.645 | 0.29/0.78/0.31 | 0.15/0.71/0.14 |
| minGRU | F2 | last 20 | 51,459 | 0.6867 | 0.299 / 0.062 | 0.455 | 0.181 | 0.631 | 0.30/0.76/0.30 | 0.16/0.69/0.15 |
| minGRU | F1 | 100 | 53,635 | 0.6867 | 0.297 / 0.050 | 0.453 | 0.181 | 0.629 | 0.31/0.76/0.29 | 0.18/0.68/0.13 |
| MLP | F3 | last 20 (flattened) | 155,267 | 0.6921 | 0.304 / 0.063 | 0.448 | 0.171 | 0.614 | 0.29/0.75/0.31 | 0.16/0.66/0.17 |
| GBT (cheap) | F2 | 100 (summaries) | 3 × 200 trees | 0.6918 | – | 0.450 | 0.174 | – | – | – |
| minGRU (F0 control) | F0 raw | 100 | 53,635 | 0.7008 | 0.286 / 0.018 | 0.442 | 0.160 | 0.632 | 0.28/0.77/0.29 | 0.13/0.71/0.16 |
| MLP | F2 | last 20 | 32,387 | 0.6981 | 0.291 / 0.031 | 0.440 | 0.156 | 0.619 | 0.27/0.75/0.30 | 0.14/0.69/0.17 |
| GRU (no MLP) | F0 raw | 100 | 169,347 | 0.6994 | 0.290 / 0.026 | 0.439 | 0.153 | 0.624 | 0.28/0.76/0.28 | 0.16/0.70/0.15 |
| DeepLOB | F0 raw (structured) | 100 | 143,907 | 0.7014 | 0.284 / −0.002 | 0.433 | 0.149 | 0.611 | 0.27/0.75/0.29 | 0.15/0.68/0.17 |
| GBT (cheap) | F0 raw | 100 (summaries) | 3 × 200 trees | 0.7171 | – | 0.430 | 0.143 | – | – | – |
| MLP | F2 | 100 (flattened) | 93,827 | 0.7142 | 0.294 / 0.047 | 0.426 | 0.138 | 0.588 | 0.27/0.73/0.28 | 0.19/0.64/0.17 |
| MLP | F2 | 1 | 17,795 | 0.7181 | 0.285 / 0.006 | 0.418 | 0.124 | 0.617 | 0.24/0.76/0.26 | 0.14/0.71/0.15 |

- **Day 7 class mix:** up 13.0%, stationary 74.3%, down 12.7%.
- **Precision on moves:** precision for up and down is 0.23–0.29 for every model, against a base rate of
  about 13%.
- **Full details:** per-class precision and recall and every confusion matrix are in
  `decision_rules_val.json`.
- **GBT rows:** they come from the cheap-classifier grid, on the same day-6/7 split and the same eligible
  windows. GBT gets 100-row summaries, i.e. last row, mean, std and last-10 mean.
- **Day-to-day variability:** across four rolling validation days (train days 1..k, validate day k+1,
  k = 3–6), GBT on F3 has MCC 0.191 ± 0.011, and the spread between days is about 0.01 for every
  configuration (`CHEAP_CLASSIFIERS.md`).

## 2. Findings

1. **Feature representation dominates.**
   - Moving from raw F0 to F3 raises MCC by +0.034 for minGRU, +0.046 for GRU and +0.051 for GBT.
   - F1 (relative prices and log volumes) alone gives minGRU +0.021.
   - The ordering F3 > F2 ≈ F1 > F0 holds for every model family and, in the cheap grid, on every rolling
     validation day and at h = 50 (GBT on F3 reaches MCC 0.288 at h = 50).
2. **Architecture differences on the same features are small.**
   - On F3, GRU (0.199), minGRU (0.194) and GBT (0.194) all fall within 0.005 MCC of each other.
   - Under the 0.02 engineering screening rule they are equivalent. That rule is a screening criterion, not
     a statistical test, and these are single-seed results.
   - minGRU reaches this with about 3× fewer parameters and MACs than GRU.
3. **Benchmarks on raw input.**
   - DeepLOB on its original structured 40-feature input (MCC 0.149) and GRU on F0 (0.153) sit level with
     minGRU on F0 (0.160).
   - None of the raw-input models comes close to the engineered-feature models.
4. **How much history the models get.** The two F2 comparisons below are matched on information.
   - *Recurrent model, 100 rows vs the last 20:* 0.188 vs 0.181 (Δ 0.007, under the screening threshold).
     Most of the useful history lies within the last 20 rows.
   - *Same last-20 rows, recurrent vs flattened MLP:* minGRU 0.181 vs MLP 0.156 (Δ 0.025). At equal
     information the recurrent model does better here.
     - This is not a pure architecture effect. The MLP's input layer has to learn temporal structure from
       120 flattened inputs, and the two models differ in parameter count and inductive bias.
     - The F3 version of the same comparison (minGRU on 100 rows vs MLP on 20 rows) gives a 0.023 gap, but
       it is not matched on information.
   - *MLP with more rows:* MLP on F2 is 0.124 with 1 row, 0.156 with 20 and 0.138 with 100. Flattening 100
     rows overfits (it early-stopped at epoch 5).
   - *GBT with more history:* GBT on F3 goes from 0.181 on the current row only to 0.194 with 100-row
     summaries. A non-recurrent model given compact history summaries matches minGRU.
5. **Convergence.** Every neural run early-stopped on validation NLL (best epoch 4–11, stopped at epoch 9–16
   of 20). Validation NLL had already passed its minimum and training loss kept falling, so no run was
   budget-limited. No extended-training runs are needed for this screening, DeepLOB included (best epoch 7,
   stopped at 12).
6. **Argmax vs offsets.** Under argmax, every model predicts stationary almost everywhere (MCC −0.002 to
   0.072). All of the useful classification shows up only after the cross-fitted offsets, consistent with
   Task 3B.

## 3. Cost table

MACs count weight multiply-accumulates only (Linear, Conv, RNN gates).
- **Window:** one forward pass over a 100-row window.
- **Streaming:** the incremental cost per new stored row when a recurrent model keeps its state. For the MLP
  and DeepLOB there is no state to reuse, so streaming = window.
- **Latency:** PyTorch batch-1 on CPU with 1 thread, median of 200 calls. It is a software reference, not an
  FPGA latency.
- **Preprocessing:** per-row costs are from `FEATURES.md`.

| Model / features | Params | Window MACs | Streaming MACs / row | CPU-1 latency (ms) | Feature preprocessing per row (FPGA) |
|---|---|---|---|---|---|
| minGRU F0 | 53,635 | 5.22 M | 52.4 k | 2.44 | none |
| minGRU F1 | 53,635 | 5.22 M | 52.4 k | 2.45 | 1 reciprocal, 20 MUL, 40 log LUT |
| minGRU F2 (100 / 20 rows) | 51,459 | 5.00 M / 1.00 M | 50.2 k | 2.50 / 0.88 | 1 reciprocal, ~4 DIV, 20 ADD, 3 LUT, 1-row register |
| minGRU F3 | 54,531 | 5.31 M | 53.3 k | 2.46 | F1 + ~6 DIV, ~40 ADD/CMP, ~10 LUT, 1 SQRT; 40-value previous-row register + 20-row return buffer |
| GRU F0 / F3 | 169,347 / 170,243 | 16.7 M | 167 k | 2.90 | as F0 / F3 |
| DeepLOB F0 | 143,907 | 39.0 M | 39.0 M (no state reuse) | 3.15 | none |
| MLP F2 (1 / 20 / 100 rows) | 17.8 k / 32.4 k / 93.8 k | 17.5 k / 32.1 k / 93.6 k | same | 0.03 | F2 + up to 100-row feature buffer |
| MLP F3 (20 rows) | 155,267 | 155 k | 155 k | 0.03 | F3 + 20-row feature buffer |
| GBT F3 (100-row summaries) | 3 × 200 trees, depth 4 | ≈ 2,400 comparisons | same | – | F3 + running mean/std over 100 rows (216 inputs) |

**Per-row cost for streaming FPGA inference.** minGRU-F3 needs about 53 k MACs per stored row, plus F3
preprocessing. That is about 3× cheaper than GRU-F3 (168 k) and about 730× cheaper than DeepLOB (39 M), at
equal or better validation performance.

## 4. Status, limitations and next steps
- **Test data:** never evaluated in Task 4. Days 8–10 were already seen in earlier phases (see the proposal
  in `results/diagnostics/FEATURES_AND_EVAL_PROPOSAL.md`).
- **Single seed and single validation day** for the neural runs. Differences under about 0.02 MCC should not
  be ranked.
- **Prepared but not launched:** P4b (conventional LSTM on F0, full minGRU and full minLSTM with Conv4 and
  MLP) in `scripts/features/neural_queue.sh P4b`.
- **Suggested next step:** carry minGRU-F3 (and GRU-F3 as the reference) into rolling-day validation with 3
  seeds, still without test, then pre-register the final test evaluation.
