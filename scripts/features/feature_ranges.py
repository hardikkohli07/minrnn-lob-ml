"""Pre-normalisation numerical ranges of every Task-4 feature on TRAINING rows (days 1-6), per segment
featurisation exactly as the protocol does it.   .venv/bin/python scripts/features/feature_ranges.py"""
import csv
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from minrnn.features import featurize  # noqa: E402
from minrnn.protocols import load_day_segments  # noqa: E402

segs = [g for g in load_day_segments(os.path.join(ROOT, "data_official", "day_segments.json")) if g["day"] <= 6]
cache = {}
names = {
    "raw": [f"{k}{i}" for i in range(1, 11) for k in ("ask_p", "ask_v", "bid_p", "bid_v")],
    "f1": [f"ask_off_bps_L{i}" for i in range(1, 11)] + [f"bid_off_bps_L{i}" for i in range(1, 11)]
          + [f"log_ask_vol_L{i}" for i in range(1, 11)] + [f"log_bid_vol_L{i}" for i in range(1, 11)],
    "f2": ["ret1", "imb_L1", "imb_L3", "imb_L5", "imb_L10", "log_spread_bps"],
}
names["f3"] = names["f1"] + ["ret1", "ret5", "ret10", "log_spread_bps", "imb_L1", "imb_L3", "imb_L5", "imb_L10",
                             "micro_dev", "ofi_L1", "ofi_L1_5", "dlog_depth_bid5", "dlog_depth_ask5", "log_vol20"]
rows = []
for fs, nm in names.items():
    X = []
    for g in segs:
        a = cache.setdefault(g["file"], np.load(os.path.join(ROOT, "data", "fi2010", g["file"])))
        raw = a[:40, g["start"]:g["end"]].T.astype(np.float64).reshape(-1, 10, 4)
        X.append(featurize(raw, 10, fs))
    X = np.concatenate(X).astype(np.float64)
    assert X.shape[1] == len(nm)
    for j, n in enumerate(nm):
        x = X[:, j]
        rows.append([fs, j, n, x.min(), np.quantile(x, 0.001), np.median(x), np.quantile(x, 0.999), x.max(),
                     x.mean(), x.std(), float(np.mean(x == 0))])
with open(os.path.join(ROOT, "results", "features", "feature_ranges.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["set", "index", "name", "min", "p0.1", "median", "p99.9", "max", "mean", "std", "frac_zero"])
    w.writerows([[r[0], r[1], r[2]] + [f"{v:.6g}" for v in r[3:]] for r in rows])
print("wrote results/features/feature_ranges.csv", len(rows), "features")
