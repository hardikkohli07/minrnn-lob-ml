"""
Per-event feature construction, shared by training, replay and live scoring (one code path, so
there is no train/serve skew).

Canonical raw event layout: array (N, L, 4), per level  [ask_price, ask_volume, bid_price, bid_volume]
(level 1 = best).  FI-2010 columns are already in this order (cols 4i..4i+3 = level i), and Kite's
5-level depth maps onto it directly.

Feature sets
------------
raw : the L*4 numbers as they are (z-scored later). Only meaningful within one dataset: FI-2010
      prices/volumes are normalised constants from Nordic stocks, so this set CANNOT be applied to NSE.
rel : scale-free, stock-agnostic set (4L + 1 features):
        log1p(ask offset from mid, bps)   x L
        log1p(bid offset from mid, bps)   x L
        log1p(ask volume share)           x L   (share of total visible depth, times 2L => mean 1)
        log1p(bid volume share)           x L
        asinh(mid change vs previous event, bps)
      Ratios of prices and shares of volume are invariant to the price/volume scaling, so the same
      transform is valid on FI-2010 and on NSE data. Absolute liquidity is deliberately discarded.

Every feature of event t depends only on events t and t-1, so featurising a whole series at once is
identical to featurising a rolling buffer (checked in tests/test_live_pipeline.py).
"""
import numpy as np

FEATURE_SETS = ("raw", "rel", "f1", "f2", "f3")
# Task 4 feature sets (documented in results/features/FEATURES.md):
#   raw (= F0): 40 DecPre LOB numbers.
#   f1: relative prices (log1p bps offset from mid, 2L) + log1p volumes in shares (2L).
#   f2: per-row version of the GBT baseline features: signed-log mid return (bps) t-1 -> t,
#       depth imbalance over levels 1, 3, 5, 10, log1p spread (bps)             -> 6 dims.
#   f3: f1 + returns over 1/5/10 rows, spread, queue imbalance L1, depth imbalance L3/5/10, microprice
#       deviation, order-flow imbalance (L1 and L1-5), change in log depth (bid, ask, top 5), rolling
#       20-row volatility                                                       -> 4L + 14 dims.
# Every feature of row t uses rows <= t of the array passed in only; callers pass ONE stock-day segment at a
# time (minrnn/protocols.py does), so differences and rolling statistics never span a segment boundary.
VOL_WINDOW = 20


def n_features(levels, feature_set):
    return {"raw": 4 * levels, "rel": 4 * levels + 1, "f1": 4 * levels, "f2": 6,
            "f3": 4 * levels + 14}[feature_set]


def sanitize(raw):
    """Fill empty deeper levels (price <= 0) with the previous level's price and zero volume."""
    raw = np.array(raw, dtype=np.float64, copy=True)
    for lvl in range(1, raw.shape[1]):
        for pcol, vcol in ((0, 1), (2, 3)):
            bad = raw[:, lvl, pcol] <= 0
            raw[bad, lvl, pcol] = raw[bad, lvl - 1, pcol]
            raw[bad, lvl, vcol] = 0.0
    return raw


def valid_rows(raw):
    """Rows usable as events: both best prices positive and book not crossed."""
    return (raw[:, 0, 0] > 0) & (raw[:, 0, 2] > 0) & (raw[:, 0, 0] >= raw[:, 0, 2])


def mid_price(raw):
    return 0.5 * (raw[:, 0, 0] + raw[:, 0, 2])


def featurize(raw, levels, feature_set="rel"):
    """raw: (N, >=levels, 4) -> float32 (N, n_features)."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(feature_set)
    if feature_set in ("f1", "f2", "f3"):
        return _task4_features(np.asarray(raw, dtype=np.float64), levels, feature_set).astype(np.float32)
    raw = np.asarray(raw)[:, :levels]
    if feature_set == "raw":
        return raw.reshape(len(raw), -1).astype(np.float32)

    raw = sanitize(raw)
    ask_p, ask_v, bid_p, bid_v = (raw[:, :, j] for j in range(4))
    mid = 0.5 * (ask_p[:, 0] + bid_p[:, 0])
    m = mid[:, None]
    ask_off = (ask_p - m) / m * 1e4
    bid_off = (m - bid_p) / m * 1e4
    tot = ask_v.sum(1, keepdims=True) + bid_v.sum(1, keepdims=True) + 1e-12
    scale = 2.0 * levels / tot
    dmid = np.zeros(len(mid))
    dmid[1:] = (mid[1:] - mid[:-1]) / mid[:-1] * 1e4
    f = np.concatenate([np.log1p(np.clip(ask_off, 0, None)), np.log1p(np.clip(bid_off, 0, None)),
                        np.log1p(ask_v * scale), np.log1p(bid_v * scale),
                        np.arcsinh(dmid)[:, None]], axis=1)
    return f.astype(np.float32)


def fit_norm(feats):
    mu = feats.mean(0, keepdims=True)
    sd = feats.std(0, keepdims=True) + 1e-8
    return mu.astype(np.float32), sd.astype(np.float32)


def apply_norm(feats, mu, sd):
    return ((feats - mu) / sd).astype(np.float32)


# ----------------------------------------------------------------------------- Task 4 feature sets
SHARES = 1e5          # FI-2010 DecPre volume divisor (volumes are shares / 1e5)


def slog(x):
    """Signed log: sign(x) * log1p(|x|)."""
    return np.sign(x) * np.log1p(np.abs(x))


def _lagged(x, k):
    """x[t - k] with the first k rows (no history in this segment) replaced by x[0]."""
    out = np.empty_like(x)
    out[k:] = x[:-k] if k else x
    out[:k] = x[0]
    return out


def _task4_features(raw10, levels, fs):
    raw = sanitize(raw10[:, :max(levels, 10)])
    ask_p, ask_v, bid_p, bid_v = (raw[:, :, j] for j in range(4))
    mid = 0.5 * (ask_p[:, 0] + bid_p[:, 0])
    logmid = np.log(mid)
    ret1 = (logmid - _lagged(logmid, 1)) * 1e4                       # bps, 0 at segment start

    def imb(L):
        b, a = bid_v[:, :L].sum(1), ask_v[:, :L].sum(1)
        return (b - a) / (b + a + 1e-12)
    spread_bps = (ask_p[:, 0] - bid_p[:, 0]) / mid * 1e4
    if fs == "f2":
        return np.column_stack([slog(ret1), imb(1), imb(3), imb(5), imb(10), np.log1p(spread_bps)])

    L = levels
    m = mid[:, None]
    f1 = np.concatenate([np.log1p(np.clip((ask_p[:, :L] - m) / m * 1e4, 0, None)),
                         np.log1p(np.clip((m - bid_p[:, :L]) / m * 1e4, 0, None)),
                         np.log1p(ask_v[:, :L] * SHARES), np.log1p(bid_v[:, :L] * SHARES)], axis=1)
    if fs == "f1":
        return f1

    ret5 = (logmid - _lagged(logmid, 5)) * 1e4
    ret10 = (logmid - _lagged(logmid, 10)) * 1e4
    micro = (ask_p[:, 0] * bid_v[:, 0] + bid_p[:, 0] * ask_v[:, 0]) / (ask_v[:, 0] + bid_v[:, 0] + 1e-12)
    micro_dev = (micro - mid) / mid * 1e4

    # order-flow imbalance between consecutive snapshots (Cont, Kukanov & Stoikov 2014), per level
    def ofi_level(i):
        bp, bv, ap, av = bid_p[:, i], bid_v[:, i], ask_p[:, i], ask_v[:, i]
        bp0, bv0, ap0, av0 = (_lagged(x, 1) for x in (bp, bv, ap, av))
        e = (bp >= bp0) * bv - (bp <= bp0) * bv0 - (ap <= ap0) * av + (ap >= ap0) * av0
        e[0] = 0.0
        return e * SHARES
    ofi = [ofi_level(i) for i in range(5)]
    dep_b, dep_a = bid_v[:, :5].sum(1) * SHARES, ask_v[:, :5].sum(1) * SHARES
    ddep_b = np.log1p(dep_b) - np.log1p(_lagged(dep_b, 1))
    ddep_a = np.log1p(dep_a) - np.log1p(_lagged(dep_a, 1))
    # rolling volatility of 1-row returns over the last VOL_WINDOW rows (fewer at segment start)
    cs1 = np.concatenate([[0.0], np.cumsum(ret1)])
    cs2 = np.concatenate([[0.0], np.cumsum(ret1 ** 2)])
    t = np.arange(len(ret1))
    lo = np.maximum(0, t - VOL_WINDOW + 1)
    n = (t - lo + 1).astype(float)
    mean = (cs1[t + 1] - cs1[lo]) / n
    var = np.maximum((cs2[t + 1] - cs2[lo]) / n - mean ** 2, 0.0)
    vol = np.sqrt(var)
    extra = np.column_stack([slog(ret1), slog(ret5), slog(ret10), np.log1p(spread_bps),
                             imb(1), imb(3), imb(5), imb(10), slog(micro_dev),
                             slog(ofi[0]), slog(sum(ofi)), ddep_b, ddep_a, np.log1p(vol)])
    return np.concatenate([f1, extra], axis=1)
