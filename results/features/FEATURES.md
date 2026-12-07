# Task 4A: feature representations F0–F3

Implementation: `minrnn/features.py` (`featurize(raw, 10, "raw"|"f1"|"f2"|"f3")`). Tests:
`tests/test_features_task4.py` (6 tests) plus `tests/test_data_audit.py` (26).
Ranges on training rows: `scripts/features/feature_ranges.py` → `feature_ranges.csv`.

## Rules that apply to every set
- **Strictly causal.** Row t uses rows ≤ t only. The test perturbs every row after t and checks that rows
  up to t are unchanged.
- **Segment-aware.** The protocol featurises each stock×day segment separately (exact segments from the
  official folds; F1–F3 refuse any protocol without them). Every lag, difference and rolling statistic
  therefore restarts at the first row of a segment.
- **Defined at a segment start.**
  - When a lag reaches before the segment start, it is replaced by the segment's first row. As a result,
    returns, order-flow imbalance (OFI) and depth changes are exactly 0 at row 0.
  - Rolling volatility uses the rows available so far, up to 20.
- **Streaming equals batch.** Featurising a prefix gives the same rows as featurising the whole segment, so
  an FPGA streaming pipeline reproduces the training features exactly.
- **Normalisation fitted on training rows only.** After the fixed transforms below, every feature is
  z-scored with the mean and std of training rows covered by a training window (`fit_norm` in
  `load_fi2010_protocol`). These constants are stored in the checkpoint. A unit test confirms they don't move
  when validation or test data change.
- Notation: p, v = price and volume at level i (DecPre); mid m_t = (a₁ + b₁)/2; volumes in shares =
  v · 10⁵; bps = 10⁴ × relative value; slog(x) = sign(x)·log1p(|x|).

## Definitions

"History" = rows before t used. Ranges are pre-z-score, 0.1st–99.9th percentile of training rows (min–max in
the CSV). FPGA cost is per stored row (one row = 10 events). DIV = divider or reciprocal + multiply;
LUT = small lookup-table function such as log or sqrt.

| Set | Feature | Definition | Dim | History | Range (p0.1–p99.9) | FPGA cost / row |
|---|---|---|---|---|---|---|
| **F0** | raw LOB | a_i, v^a_i, b_i, v^b_i, i = 1..10 (DecPre) | 40 | 0 | prices 0.12–0.37; volumes 1e-5–0.6 | none (input wires) |
| **F1** | ask offsets | log1p(10⁴ (a_i − m_t)/m_t) | 10 | 0 | 0.87–3.48 | 1 DIV (1/m shared), 10 MUL, 10 LUT |
| | bid offsets | log1p(10⁴ (m_t − b_i)/m_t) | 10 | 0 | 0.87–3.48 | 10 MUL, 10 LUT |
| | log volumes | log1p(10⁵ v_i), ask and bid | 20 | 0 | 0.69–10.5 | 20 LUT (leading-zero count + log2 table) |
| **F2** (per row) | return | slog(10⁴ (log m_t − log m_{t−1})) | 1 | 1 | −2.7–2.7 | 1 LUT (log m), 1 SUB, 1 LUT |
| | depth imbalance | (Σ_{i≤L} v^b_i − Σ v^a_i)/(Σ v^b_i + Σ v^a_i), L = 1, 3, 5, 10 | 4 | 0 | −1…1 | prefix sums (20 ADD), 4 DIV |
| | spread | log1p(10⁴ (a₁ − b₁)/m_t) | 1 | 0 | 1.32–4.16 | 1 MUL (1/m shared), 1 LUT |
| **F3** | F1 block | as F1 | 40 | 0 | as F1 | as F1 |
| | returns | slog of 10⁴ log-mid change over 1, 5, 10 rows | 3 | 10 | ±2.7, ±3.2, ±3.6 | 10-deep log-mid shift register, 3 SUB, 3 LUT |
| | spread | as F2 | 1 | 0 | 1.32–4.16 | shared |
| | queue + depth imbalance | as F2 (L1 is the Gould–Bonart queue imbalance) | 4 | 0 | −1…1 | as F2 |
| | microprice deviation | slog(10⁴ (μ_t − m_t)/m_t), μ = (a₁v^b₁ + b₁v^a₁)/(v^a₁ + v^b₁) | 1 | 0 | −2.8–2.9 | 2 MUL, 1 DIV, 1 LUT |
| | order-flow imbalance | e_i = 1{b_i ≥ b′_i}v^b_i − 1{b_i ≤ b′_i}v^b′_i − 1{a_i ≤ a′_i}v^a_i + 1{a_i ≥ a′_i}v^a′_i (′ = row t−1); slog(e₁), slog(Σ_{i≤5} e_i) | 2 | 1 | ±8.6, ±10.5 | previous-row registers (20 values), 20 CMP, ~20 ADD, 2 LUT |
| | depth change | Δ log1p(10⁵ Σ_{i≤5} v_i), bid and ask | 2 | 1 | ±1.0, ±1.1 | 2 LUT (shared with log volumes), 2 SUB |
| | rolling volatility | log1p(std of 1-row returns over the last ≤ 20 rows) | 1 | 19 | 0–2.48 | 20-deep buffer, running Σr and Σr², 1 DIV (constant 1/20), 1 SQRT LUT, 1 LUT |

Dimensions: F0 = 40, F1 = 40, F2 = 6 (per row), F3 = 54. The GBT's original 25 features are F2 with the
return lagged 0..19 rows (`scripts/diagnostics/baselines.py:window_features`). That is the same formulas
stacked over history.

**FPGA summary.** F0 needs no preprocessing. F1 and F2 need one reciprocal of the mid per row, plus
fixed-function lookup tables for log1p and log. F3 adds a 20-row return buffer, the previous-row book (40
registers), about 20 comparators for OFI, and one square root. Every feature can be computed in a fixed number
of pipeline stages per row; none needs data beyond 20 rows back. The model input window (100 rows) dominates
storage either way.

**Points to watch**
- Microprice deviation and the level-1 imbalance carry overlapping information.
- About 76% of 1-row returns are exactly 0. The signed-log transform keeps them at 0.
- OFI is heavy-tailed even after slog (std ≈ 4.5–6.8), but the z-score handles it.
- Raw F0 volumes are extremely skewed: z-scored F0 runs up to 36 standard deviations. F1's log volumes fix
  that (range about ±5–8 standard deviations).
