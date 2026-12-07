# File map — minrnn_lob (FI-2010 minGRU/minLSTM, FPGA thesis)

Last updated 2026-12-07 (cleanup done: legacy results moved to `results/_archive_historical/`, duplicates deleted).

Status key:
- **CURRENT**: used by the corrected (forward-label) pipeline.
- **LEGACY**: kept for reproducibility of earlier phases; don't build on it.
- **DELETE?**: a proven duplicate or leftover; removed only after approval.
- **PLANNED**: not written yet.

## Code

### `minrnn/` (library)
| File | Contents | Status |
|---|---|---|
| `cells.py` | minGRU, minLSTM, log-space parallel scan + sequential step | CURRENT |
| `models.py` | `LOBModel` block (Conv4 → mixer → Down → MLP) with mixers minLSTM / minGRU / LSTM / GRU / Transformer; `DeepLOB`; `WindowMLP`; `LastRows` (history control) | CURRENT |
| `features.py` | feature sets `raw` (F0), `rel` (NSE), `f1`, `f2`, `f3` | CURRENT |
| `protocols.py` | splits `historical` / `days7_8_9-10` / `days6_7_8-10` (+ rolling folds); labels `shipped` / `realigned` / `forward`; purge | CURRENT |
| `data.py` | original FI-2010 loader (historical 80/20) + NSE recorder loader | LEGACY for FI-2010 (kept untouched); CURRENT for NSE |
| `labels.py` | smoothed-return labels for NSE data | CURRENT (NSE only) |

### Entry points (repo root)
| File | Purpose | Status |
|---|---|---|
| `train.py` | one training run. Options: protocol, labels, features, loss, `--select-by`, `--optimizer`, gates, `--clean`, `--no-test` | CURRENT |
| `run_all.py`, `make_tables.py`, `make_figures.py`, `bench_runtime.py` | historical-protocol sweep and tables | LEGACY |
| `README.md` | describes the historical protocol only | LEGACY: needs a rewrite (PLANNED) |
| `live/` | NSE/Kite recorder, replay, live scorer | CURRENT (separate track, unused in FI-2010 work) |
| `notebooks/train_gpu.ipynb` | Colab notebook for the historical protocol | LEGACY |

### `scripts/` by phase
| Folder | Phase | Status |
|---|---|---|
| `download_fi2010.py`, `speed_check.py` | setup | CURRENT |
| `ablation/` (paths now point to `results/_archive_historical/`; `train_diag.py`, `run_ablation.sh`, `analyze.py`, `macs.py`, `bench_latency.py`, `verify.py`, `run_diag.sh`) | Conv4/MLP ablation, historical labels (5 Dec) | LEGACY. `macs.py` and `bench_latency.py` are superseded by `features/model_costs.py`; `train_diag.py` is superseded by `train.py --min-epochs`-style flags |
| `data_audit/` (`fi2010_raw.py`, `audit_lib.py`, `run_audit.py`, `recover_segments.py`) | leakage audit + exact stock-day segments | CURRENT |
| `corrected/` (`run_seed0.sh`, `val_baselines.py`, `logit_adjust.py`) | realigned-label seed-0 runs, post-hoc logit adjustment | LEGACY results; `logit_adjust.py` and `val_baselines.py` are imported by newer scripts (keep) |
| `diagnostics/` (`baselines.py`, `analyse_predictions.py`, `decision_rules.py`, `fair_baselines.py`, `class_weight_runs.sh`) | forward labels, baselines, Task 3/3B | CURRENT |
| `features/` (`feature_ranges.py`, `cheap_classifiers.py`, `model_costs.py`, `neural_matrix.sh`, `neural_queue.sh`, `queue_p3_p4.sh`) | Task 4 | CURRENT; `queue_p3_p4.sh` was a one-off queue (LEGACY) |
| `deeplob/` (`run_deeplob_recipes.sh`, `run_shipped_labels.sh`, `label_comparison.py`) | DeepLOB recipe check, shipped vs forward labels | CURRENT |

### `tests/`
| File | Covers | Status |
|---|---|---|
| `test_equivalence.py` | minGRU/minLSTM parallel == sequential | CURRENT (run as `python -m tests.test_equivalence`) |
| `test_live_pipeline.py` | live/rel feature pipeline | CURRENT (NSE track) |
| `test_data_audit.py` | protocols, purge, realigned/forward labels, normalisation, segments (26 tests) | CURRENT |
| `test_features_task4.py` | F1–F3 causality, streaming = batch, segment isolation (6 tests) | CURRENT |

## Results (`results/`)
| Folder | What | Labels / split | Status |
|---|---|---|---|
| `_archive_historical/main/` (17 MB) | 24 historical runs (6 models × 4 horizons) | shipped, 80/20 | LEGACY (leaky labels), archived |
| `_archive_historical/ablation_k10_s0/`, `…/ablation_k10_s0_diag/` | Conv4/MLP ablation A0–A3 | shipped, 80/20 | LEGACY, archived |
| `data_audit/` | leakage audit deliverables + segment recovery | – | CURRENT (reference) |
| `_archive_historical/corrected_k10_s0/` | minLSTM / minGRU seed 0, logit adjustment | realigned, days 1–6/7 | LEGACY (realigned labels still leak), archived |
| `diagnostics/` | forward vs realigned baselines, prediction analysis, fair calibrated comparison | forward | CURRENT |
| `classweight_k10_s0_forward/` | Task 3 loss variants (minGRU) | forward | CURRENT |
| `features/` | feature docs, cheap-classifier grid, Task 4 report | forward | CURRENT |
| `features_neural_k10_s0/` | Task 4 neural matrix (minGRU / MLP / GRU / DeepLOB) | forward | CURRENT (main reference) |
| `deeplob_recipes_k10_s0/` | DeepLOB paper and official-code recipes | forward | CURRENT |
| `shipped_labels_k10_s0/` | same models on the paper's shipped labels | shipped, days 1–6/7 | IN PROGRESS (minGRU-F0 run interrupted at epoch 9; DeepLOB running) |
| `_archive_historical/RESULTS.md`, `runtime.*`, `forget_bias_init.png` | historical tables and figures | shipped | LEGACY, archived |

## Data
| Path | Size | Status |
|---|---|---|
| `data/*.txt` + `data/fi2010/*.npy` | 964 MB | CURRENT (byte-identical to the official release) |
| `data_official/day_segments.json` | 10 KB | CURRENT (exact stock × day segments) |
| `data_official/fairdata/extracted/` | – | DELETED 2026-12-07 (re-extract from the zip to rerun `recover_segments.py`) |
| `data_official/fairdata/pkg/.../BenchmarkDatasets.zip` | 1.7 GB | CURRENT (official archive, SHA-256 verified) |
| `data.zip`, `data 2.zip` | – | DELETED 2026-12-07 (were CRC-identical to `data/`) |
| `results.zip` | – | DELETED 2026-12-07 (was CRC-identical to `results/main/`) |

## Planned
| Item | Purpose |
|---|---|
| `results/label_comparison/` (`scripts/deeplob/label_comparison.py`) | shipped vs forward labels, validation + one-off test scoring |
| rolling-day, 3-seed validation of minGRU-F3 (+ GRU-F3 reference) | robust ranking before a pre-registered final test |
| `PREREGISTRATION.md` | frozen config, decision rule, seeds, metrics before the final test |
| `features: "causal"` FPGA fixed-point variant + quantisation scripts | after the architecture is frozen |
| README rewrite | describe the corrected protocol and how to run it |

Note: run JSONs inside `_archive_historical/` still record their original `checkpoint` paths (historical record). The legacy scripts' path constants were updated to the archive; `run_all.py` still writes new runs to `results/main/`.
