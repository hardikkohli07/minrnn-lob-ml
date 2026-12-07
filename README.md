# minLSTM / minGRU on FI-2010 (limit order book mid-price direction)

Port of the minimal RNNs from *"Were RNNs All We Needed?"* (Feng et al.), Appendix A/B,
evaluated on the FI-2010 LOB benchmark and reported in the paper's table format.

## Quick start (macOS, Apple silicon)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/download_fi2010.py        # ~56 MB zip -> data/fi2010/*.npy  (~2 min)
python -m tests.test_equivalence          # parallel (train) == sequential (inference) mode
python scripts/speed_check.py             # ms/step on cpu vs mps -> pick the faster device

# 1 seed first, to get a full table quickly; then the paper-style 3 seeds (resumable)
caffeinate -i python run_all.py main --seeds 0 -- --device mps
caffeinate -i python run_all.py main      -- --device mps
caffeinate -i python run_all.py ablation  -- --device mps
caffeinate -i python run_all.py init      -- --device mps
python bench_runtime.py --device mps

python make_tables.py      # -> results/RESULTS.md (paper-style tables)
python make_figures.py     # -> results/forget_bias_init.png
```

Anything after `--` is forwarded to `train.py` (e.g. `-- --device cpu --batch-size 128`).
Every finished run is saved as JSON and skipped on re-launch, so you can stop/resume freely.
A fanless MacBook Air will throttle on long runs; that only affects wall-clock time.

Single run: `python train.py --model minlstm --horizon 50 --seed 0`

## Protocol (standard "Setup 2", as in DeepLOB / LOBCAST)

| | |
|---|---|
| Data | FI-2010, NoAuction, DecPre normalisation; 5 Finnish stocks, 10 trading days |
| Train / val | first 7 days, chronological 80 / 20 split |
| Test | last 3 days (Test_CF_7, _8, _9 concatenated) |
| Input | last T = 100 LOB events × 40 features (10 levels × ask/bid price/volume), z-scored with train stats |
| Target | mid-price direction (up / stationary / down) at horizon k ∈ {10, 20, 50, 100} events |
| Metrics | Accuracy, macro Precision / Recall / F1 (macro-F1 is the headline metric: k = 10 is ~60% "stationary") |
| Seeds | 3 (mean ± std), as in the paper's App. D |

## Architecture (paper App. C.2)

`Linear(40→d) → [Conv4 → minRNN (hidden d·e) → Down(d·e→d) → MLP] × L → LayerNorm → Linear(d→3)` on the last event,
pre-norm residual blocks. Defaults: d = 64, L = 2, expansion e = 2, dropout 0.1.
Baselines swap only the sequence mixer inside the identical block (GRU, LSTM, causal Transformer),
plus DeepLOB (Zhang et al., 2019) as the domain-specific reference model.

Training (paper LRA recipe): AdamW, lr 1e-3, weight decay 0.01, 10% linear warm-up + cosine decay,
grad-clip 1.0, batch 256, up to 20 epochs, early stopping on validation macro-F1 (patience 5).
Training uses the log-space parallel scan; validation/test use the sequential mode, as the paper
prescribes for inference (identical outputs, verified).

## Notes on the paper's code

* Listing 2 uses `tilde_h` but defines `h_tilde` (NameError).
* Listing 8 uses `log_g(h_0)`, Listing 10 uses `torch.log(h_0)`: inconsistent conventions for h₀.
  Here h₀ lives in hidden-state space and `torch.log(h_0)` is used in both cells; `h_0=None`
  means a zero initial state and is handled by dropping the h₀ term from the scan.
* The f / i / h̃ projections are fused into one `Linear` (mathematically identical, faster).
* On Apple MPS, `PYTORCH_ENABLE_MPS_FALLBACK=1` is set automatically so any unsupported op
  (e.g. `logcumsumexp` on older PyTorch builds) silently runs on CPU instead of crashing. If
  `speed_check.py` shows MPS slower than CPU for the minRNNs, use `--device cpu`.

## Not included

* **Mamba**: the official `mamba-ssm` kernels require CUDA; there is no supported Apple-silicon build.
* Literature numbers for FI-2010 are **not** mixed into the tables: published scores use differing
  labelling, splits and metrics, and the LOBCAST re-evaluation (Prata et al., 2024) found many do
  not reproduce. All baselines here are trained under the identical pipeline instead.

## Files

```
minrnn/cells.py        minGRU, minLSTM, log-space parallel scan (+ sequential step)
minrnn/models.py       paper-style block, GRU/LSTM/Transformer mixers, DeepLOB
minrnn/data.py         FI-2010 loader, windowing, splits
train.py               one run -> results/<dir>/<tag>.json
run_all.py             sweeps: main | ablation | init | all
make_tables.py         paper-format markdown tables
make_figures.py        forget-gate bias curves (paper Fig. 5 analogue)
bench_runtime.py       inference runtime (paper Figs. 3/4 analogue) + per-event streaming latency
tests/                 parallel-vs-sequential equivalence
scripts/               dataset download, device speed check
```

---

# Live testing on Indian (NSE) data

## Read this first: what is and is not possible

* **A model trained on FI-2010 cannot be pointed at NSE as-is.** FI-2010 is 10 days of 5 Nordic stocks from 2010 with
  normalised prices/volumes; its raw numbers mean nothing for an NSE stock. The `rel` feature set (log price offsets
  from mid in bps, volume shares, mid change) is scale-free and *can* be computed on both, so you can (a) evaluate an
  FI-2010-trained `--features rel --levels 5` model on NSE as a zero-shot transfer experiment (expect near-chance),
  (b) fine-tune it on recorded NSE data (`--init-from`), or (c) train from scratch on NSE recordings (`--data nse`).
* **Kite Connect has 5 depth levels, not 10 or 20** ("we only offer 5 level market depth on Kite Connect", Zerodha forum).
  Live data needs the paid Connect plan (₹500/month); the free Personal plan has no market data.
  Dhan advertises 20-level depth; its Data API is ₹499/month and I could not confirm from its public pages that 20-level
  depth is included, so verify before paying.
* A Kite tick is a depth snapshot sent when any of the 5 levels changes. That is close to, but not the same thing as,
  FI-2010's event stream, and the tick rate is not documented as guaranteed. `exchange_timestamp` has 1-second
  resolution, so the recorder also stores local receive time.
* **Data terms:** Zerodha's FAQ says displaying/redistributing Kite data on external platforms breaches exchange
  data-vending policy. Keep recordings on your own machine and train NSE models locally; do not upload them to Kaggle/Colab
  unless Zerodha confirms that is allowed.
* **No orders are placed by any of this code.** Predicting mid-price direction is not a trading strategy: spreads, fees
  (STT, brokerage), latency and queue position decide profitability, and none of that is modelled.

## Workflow

```bash
pip install -r requirements-live.txt
export KITE_API_KEY=...                       # from developers.kite.trade
python -m live.kite_login                     # once per day; secret is typed hidden, only the token is saved

# 1) Record depth (9:15-15:30 IST; stops itself). Start with ~5 liquid names; do this for >= 5 trading days.
python -m live.collect_kite --symbols RELIANCE HDFCBANK INFY TCS ICICIBANK --out recordings

# 0) (optional, once) an FI-2010 model that uses the scale-free features, to fine-tune from later:
python train.py --features rel --levels 5 --horizon 50 --layers 3 --d-model 128 --forget-bias 3 \
       --device mps --out-dir results/fi --tag minlstm_fi_rel5_k50

# 2) Train on your recordings (local; 5 levels, scale-free features). Optionally start from an FI-2010 checkpoint:
python train.py --data nse --rec-dir recordings --horizon 50 --device mps --out-dir results/nse --tag minlstm_nse_k50
python train.py --data nse --rec-dir recordings --horizon 50 --device mps --out-dir results/nse --tag ft_k50 \
       --init-from results/fi/minlstm_fi_rel5_k50.pt          # (FI ckpt trained with --features rel --levels 5)

# 3) Live scoring while recording (read-only), logging a prediction per event:
python -m live.collect_kite --symbols RELIANCE INFY --out recordings \
       --ckpt results/nse/minlstm_nse_k50.pt --pred-out live_preds

# 4) After the session (labels need k future events): did it beat the baselines?
python -m live.evaluate_live --preds "live_preds/*.csv" --ckpt results/nse/minlstm_nse_k50.pt
```

`live.evaluate_live` reports accuracy / macro-P / R / F1, the confusion matrix, two baselines (always predict the most
common class; persistence of the recent move) and a block-bootstrap 95% CI. Judge a model by **macro-F1 vs the
majority baseline**, not accuracy: on FI-2010 at k=10 the do-nothing "always stationary" predictor scores 70.7% accuracy
(macro-F1 0.276) on the test set. Majority-class reference for the test set: k=10 70.7%/0.276, k=20 62.1%/0.255,
k=30 56.1%/0.240, k=50 47.3%/0.214, k=100 34.4%/0.171 (accuracy / macro-F1).

Label thresholds are fitted **per symbol on training data** (default: ~1/3 of events "stationary") and reused unchanged
for validation, test and live scoring. The FI-2010 fixed 0.2% threshold is meaningless for NSE large caps.

## Cloud GPU

`notebooks/train_gpu.ipynb` runs on Kaggle or Colab (free tiers; Kaggle's weekly GPU quota is commonly reported as ~30 h
but is not published by Kaggle; Colab free gives no guarantee). Use it only for FI-2010 training; run `speed_check`
there first - at T=100 cuDNN LSTMs are very fast, so a free GPU is not guaranteed to beat an M4 for these small models.
Run live scoring on your own machine: the forward pass is a few ms on CPU, and cloud notebooks are not built for a
6-hour market session with a daily-login broker token.

## Files added for live use

```
minrnn/features.py    scale-free 'rel' features + 'raw'; one code path for training and live
minrnn/labels.py      FI-2010-style smoothed mid-price labels, per-symbol thresholds
live/ticks.py         Kite tick -> event, CSV recorder, session filter, TickHandler (testable without a broker)
live/scorer.py        rolling-window LiveScorer (identical to training, tested)
live/kite_login.py    daily login (token file, chmod 600)       live/collect_kite.py   record + score
live/replay.py        run the live path offline on recordings   live/evaluate_live.py  score logs vs outcomes
tests/test_live_pipeline.py   synthetic end-to-end test of all of the above
notebooks/train_gpu.ipynb     Kaggle/Colab training
```

## Included training data and checkpoints

The four `data/fi2010/*.npy` files contain the 40 feature rows and five label rows
used by the training loader. They are compact float32 conversions of the
NoAuction DecPre data from Adamantios Ntakaris, Martin Magris, Juho Kanniainen,
Moncef Gabbouj, and Alexandros Iosifidis, **Benchmark Dataset for Mid-Price
Forecasting of Limit Order Book Data with Machine Learning Methods**.
[Fairdata dataset record](https://etsin.fairdata.fi/dataset/73eb48d7-4dbc-4a10-a52a-da745b47a649) ·
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

The saved model checkpoints are beside their associated run reports in
`results/`. The original FI-2010 text files and archive are available from
the dataset record above.
