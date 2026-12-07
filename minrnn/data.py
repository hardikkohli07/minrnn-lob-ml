"""
Datasets.

FI-2010 (Ntakaris et al., 2018), "NoAuction / DecPre", standard DeepLOB protocol:
  * train: first 7 days (Train_..._CF_7), split 80/20 chronologically into train / validation
  * test : last 3 days (Test_..._CF_7, _8, _9 concatenated)
  * input: last T = 100 events; label = mid-price direction k events ahead (k in 10,20,30,50,100)
  * classes: 0 = up, 1 = stationary, 2 = down

Recorded NSE data (written by live/collect_kite.py): one CSV per symbol per day
  rec_dir/<SYMBOL>_<YYYY-MM-DD>.csv  with columns
  ts_recv, ltp, a_p1, a_v1, b_p1, b_v1, ... a_p5, a_v5, b_p5, b_v5, ts_exch
Each (symbol, day) file is its own segment: windows never straddle two segments.
"""
import glob
import os
from collections import defaultdict

import numpy as np
import torch

from .features import apply_norm, featurize, fit_norm, mid_price, valid_rows
from .labels import fit_threshold, smoothed_return, to_labels

HORIZONS = {10: 0, 20: 1, 30: 2, 50: 3, 100: 4}
TRAIN_FILE = "Train_Dst_NoAuction_DecPre_CF_7.npy"
TEST_FILES = ["Test_Dst_NoAuction_DecPre_CF_7.npy",
              "Test_Dst_NoAuction_DecPre_CF_8.npy",
              "Test_Dst_NoAuction_DecPre_CF_9.npy"]


class WindowedSplit:
    """(N, F) features + (N,) labels -> (B, T, F) windows built on the fly. Label -1 = unusable.
    `seg` (N,) optional segment ids: windows that span two segments are skipped."""

    def __init__(self, X, y, T, seg=None):
        self.X, self.T = X, T
        self.windows = X.unfold(0, T, 1)                    # (N-T+1, F, T) view, no copy
        self.labels = y[T - 1:]
        valid = self.labels >= 0
        if seg is not None:
            valid &= seg[T - 1:] == seg[:len(seg) - T + 1]
        self.index = valid.nonzero().squeeze(1)

    def __len__(self):
        return int(self.index.numel())

    def batches(self, batch_size, shuffle, device, generator=None, max_samples=None):
        idx = self.index
        if shuffle:
            idx = idx[torch.randperm(len(idx), generator=generator)]
        if max_samples is not None:
            idx = idx[:max_samples]
        for s in range(0, len(idx), batch_size):
            b = idx[s:s + batch_size]
            xb = self.windows[b].transpose(1, 2).contiguous()
            yield xb.to(device, non_blocking=True), self.labels[b].to(device, non_blocking=True)


def _t(a):
    return torch.from_numpy(np.ascontiguousarray(a))


# --------------------------------------------------------------------------- FI-2010
def load_fi2010(data_dir, horizon=10, T=100, val_frac=0.2, levels=10, feature_set="raw"):
    if horizon not in HORIZONS:
        raise ValueError(f"horizon must be one of {list(HORIZONS)}")
    r = 40 + HORIZONS[horizon]
    tr = np.load(os.path.join(data_dir, TRAIN_FILE))
    te = np.concatenate([np.load(os.path.join(data_dir, f)) for f in TEST_FILES], axis=1)

    def feats(a):
        raw = a[:40].T.astype(np.float64).reshape(-1, 10, 4)
        return featurize(raw, levels, feature_set)

    Xtr, ytr = feats(tr), tr[r].astype(np.int64) - 1
    Xte, yte = feats(te), te[r].astype(np.int64) - 1
    n_tr = int(len(Xtr) * (1 - val_frac))
    Xa, ya, Xv, yv = Xtr[:n_tr], ytr[:n_tr], Xtr[n_tr:], ytr[n_tr:]
    mu, sd = fit_norm(Xa)
    Xa, Xv, Xte = (apply_norm(x, mu, sd) for x in (Xa, Xv, Xte))
    info = {"mu": mu, "sd": sd, "levels": levels, "feature_set": feature_set,
            "n_features": Xa.shape[1], "label_thr": 0.002, "source": "fi2010"}
    return (WindowedSplit(_t(Xa), _t(ya), T), WindowedSplit(_t(Xv), _t(yv), T),
            WindowedSplit(_t(Xte), _t(yte), T), info)


# --------------------------------------------------------------------------- recorded NSE
def read_recording(path, levels=5):
    """-> (ts_recv (n,), raw (n, levels, 4)) with unusable rows (empty/crossed best quotes) dropped."""
    a = np.loadtxt(path, delimiter=",", skiprows=1, usecols=range(0, 2 + 4 * 5), ndmin=2)
    ts = a[:, 0]
    raw = a[:, 2:].reshape(len(a), 5, 4)[:, :levels]
    ok = valid_rows(raw)
    return ts[ok], raw[ok]


def _name_parts(path):
    base = os.path.basename(path)[:-4]
    sym, day = base.rsplit("_", 1)
    return sym, day


def load_recorded(rec_dir, symbols=None, horizon=50, T=100, levels=5, feature_set="rel",
                  stat_frac=1 / 3, min_events=None):
    """Chronological train/val/test split of recorded NSE sessions.
    >=3 recorded days: the last ~15% of days are test, the ~15% before that validation, rest train.
    <3 days: each session is cut chronologically 70/15/15 with a (T+horizon) gap at the cuts."""
    if feature_set == "raw":
        raise ValueError("feature_set 'raw' is dataset-specific; use 'rel' for recorded NSE data")
    files = sorted(glob.glob(os.path.join(rec_dir, "*.csv")))
    segs = []
    for f in files:
        sym, day = _name_parts(f)
        if symbols and sym not in symbols:
            continue
        ts, raw = read_recording(f, levels)
        if len(ts) >= (min_events or (T + horizon + 50)):
            segs.append({"sym": sym, "day": day, "raw": raw, "file": f})
    if not segs:
        raise FileNotFoundError(f"no usable recordings in {rec_dir}")

    days = sorted({s["day"] for s in segs})
    parts = {"train": [], "val": [], "test": []}
    if len(days) >= 3:
        n_te = max(1, round(0.15 * len(days)))
        n_va = max(1, round(0.15 * len(days)))
        test_d, val_d = set(days[-n_te:]), set(days[-n_te - n_va:-n_te])
        for s in segs:
            parts["test" if s["day"] in test_d else "val" if s["day"] in val_d else "train"].append((s["sym"], s["raw"]))
        mode = f"by day ({len(days)} days: {len(days) - n_te - n_va} train / {n_va} val / {n_te} test)"
    else:
        gap = T + horizon
        for s in segs:
            n = len(s["raw"])
            a, b = int(0.7 * n), int(0.85 * n)
            parts["train"].append((s["sym"], s["raw"][:a]))
            parts["val"].append((s["sym"], s["raw"][a + gap:b]))
            parts["test"].append((s["sym"], s["raw"][b + gap:]))
        mode = f"within-session 70/15/15 ({len(days)} day(s)); record >=3 days for a day-level split"

    # Label threshold per symbol (fitted on that symbol's TRAIN data only): stocks differ by orders of magnitude
    # in volatility-per-event, so one pooled threshold would make some stocks ~all "stationary" and others ~none.
    rets = defaultdict(list)
    for sym, r in parts["train"]:
        if len(r) > T + horizon:
            rets[sym].append(smoothed_return(mid_price(r), horizon))
    thr = {sym: fit_threshold(v, stat_frac) for sym, v in rets.items()}
    thr["__global__"] = fit_threshold([x for v in rets.values() for x in v], stat_frac)

    def build(items):
        F, Y, S = [], [], []
        for i, (sym, r) in enumerate(items):
            if len(r) <= T + horizon:
                continue
            F.append(featurize(r, levels, feature_set))
            Y.append(to_labels(smoothed_return(mid_price(r), horizon), thr.get(sym, thr["__global__"])))
            S.append(np.full(len(r), i, dtype=np.int64))
        return np.concatenate(F), np.concatenate(Y), np.concatenate(S)

    Xa, ya, sa = build(parts["train"])
    Xv, yv, sv = build(parts["val"])
    Xt, yt, st = build(parts["test"])
    mu, sd = fit_norm(Xa)
    Xa, Xv, Xt = (apply_norm(x, mu, sd) for x in (Xa, Xv, Xt))
    info = {"mu": mu, "sd": sd, "levels": levels, "feature_set": feature_set,
            "n_features": Xa.shape[1], "label_thr": thr, "source": "nse", "split_mode": mode,
            "symbols": sorted({s["sym"] for s in segs}), "days": days}
    return (WindowedSplit(_t(Xa), _t(ya), T, _t(sa)), WindowedSplit(_t(Xv), _t(yv), T, _t(sv)),
            WindowedSplit(_t(Xt), _t(yt), T, _t(st)), info)
