# Proposal: causal feature representations and a stronger final evaluation

## 1. Current feature extraction (`minrnn/features.py`)
- **`raw`** (used in every FI-2010 run): the 40 DecPre LOB numbers, z-scored with training statistics.
  - Prices: absolute price levels differ about 3× between stocks (≈0.12–0.37), so the network must learn
    price-level-invariant structure from absolute numbers.
  - Volumes: heavy-tailed and untransformed (max/min ≈ 6·10⁴).
  - Returns: no price change, spread or imbalance is given explicitly.
- **`rel`** (built for NSE transfer): log1p price offsets from mid in bps, log1p depth shares and asinh mid
  change. It is causal, using rows t and t−1 only.
- The shipped hand-crafted rows 41–144 should **not** be used. They differ between CV folds for the same
  day (`segment_recovery.json`), so their preprocessing is fold-dependent and undocumented.

## 2. Proposed causal per-row representation (every feature uses rows ≤ t only)

| Group | Features (per stored row t) | Rationale / reference |
|---|---|---|
| Relative prices | (p_i − mid_t)/mid_t in bps for 10 ask and 10 bid levels, log1p | Scale-free across stocks; makes the five stocks comparable |
| Spread | log(spread_t / mid_t, bps); spread in ticks (tick = 1e-4 DecPre) | Wide spreads change move probability |
| Transformed volumes | log1p(volume) per level; depth share v_i / Σ v; cumulative depth to level L (L = 1, 3, 5, 10) | Heavy tails; shares are invariant to stock-level liquidity |
| Returns | log mid change t−1→t and over 5 and 10 rows; microprice deviation (μ_t − mid_t)/mid_t, μ = (a·V_b + b·V_a)/(V_a + V_b) | Short-horizon momentum/reversal; microprice anticipates the next mid move |
| Queue imbalance | (V_b1 − V_a1)/(V_b1 + V_a1); depth-weighted imbalance over levels 1–3, 1–5, 1–10 | Gould & Bonart (2016), *Queue imbalance as a one-tick-ahead price predictor in a limit order book* |
| Snapshot liquidity changes | Order-flow imbalance between consecutive snapshots, e_t = 1{b_t ≥ b_{t−1}}V_b,t − 1{b_t ≤ b_{t−1}}V_b,t−1 − 1{a_t ≤ a_{t−1}}V_a,t + 1{a_t ≥ a_{t−1}}V_a,t−1, at level 1 and multi-level; Δlog depth per side | Cont, Kukanov & Stoikov (2014), *The price impact of order book events*; Xu, Gould & Howison (2018), multi-level OFI |

Implementation rules:
- **New, selectable feature set:** add it as a third `feature_set` (`"causal"`) in `features.py`. `raw` and
  `rel` stay unchanged for reproducibility.
- **No cross-segment differences:** features that use row t−1 (returns, OFI, Δdepth) are set to 0 at the
  first row of each stock×day segment, so no difference spans an overnight gap or a stock change.
- **Training-only normalisation:** OFI is normalised by the average level-1 depth of the training rows for
  that stock (the stock index from the recovered segments). All z-score statistics come from training rows
  only.
- **Unit tests** should check two things: featurising a whole segment gives the same result as a rolling
  buffer (as `tests/test_live_pipeline.py` already does for `rel`), and no feature changes when future rows
  are altered.
- **First comparison:** run the same minGRU-no-MLP configuration on `raw`, `rel` and `causal`, plus the small
  GBT on the per-row `causal` features of row t. Do this on the label protocol chosen first, with validation
  only.

## 3. Limitation of the current test period
- **Days 8–10 are no longer untouched:**
  - The historical study scored them for all 30 runs.
  - The audit and the corrected seed-0 runs each scored them once more.
  - The logit-adjustment study scored the validation-chosen rules on them.
  - Architecture and label decisions have been made with those numbers visible.
- **Consequence:** any further score on days 8–10 is an optimistic estimate of out-of-sample performance.
  Selecting more designs while looking at it would turn it into a second validation set.

## 4. Proposed final evaluation protocol
1. **Develop on days 1–7 only.** Use anchored rolling-origin validation: train on days 1..k, validate on day
   k+1, for k = 3, 4, 5, 6, giving 4 folds. Report the mean and spread across folds. Every choice is made
   on these folds and never on days 8–10: label protocol, loss, decision offsets, features, early stopping
   and architecture.
2. **Pre-register before touching days 8–10.** Write down the frozen configuration, the decision rule
   (offsets fitted on the development folds), the seed list (e.g. 5 seeds), the metrics (macro-F1, MCC,
   per-class F1) and the baselines (persistence, Markov-2, small GBT). Save the file with its SHA-256 hash.
3. **Evaluate days 8–10 once.**
   - Report per-day and per-stock results.
   - Give 95% confidence intervals from a stock×day block bootstrap.
   - Run paired tests against the best baseline on identical windows (block bootstrap of the macro-F1
     difference).
   - State in the report that days 8–10 were inspected earlier in the project.
4. **Add a genuinely unseen test set.**
   - FI-2010 has only 10 days, so the strongest available evidence is a fresh dataset the pipeline has
     never seen.
   - Option 1: the repository's NSE recorder (`live/collect_kite.py`) can record at least 5 new trading
     days. This needs the scale-free `rel`/`causal` features and a training-fitted label threshold.
   - Option 2: a licensed LOBSTER sample.
   - Evaluate once, with the frozen pipeline and decision rule.
