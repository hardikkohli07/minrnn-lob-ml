"""
Mid-price direction labels, FI-2010 / DeepLOB style:
    l_t = ( mean(mid[t+1 .. t+k]) - mid[t] ) / mid[t]
    up (0) if l_t > thr,  down (2) if l_t < -thr,  else stationary (1);   -1 where fewer than k future events exist.

FI-2010 ships fixed thr = 0.002 labels. For other markets a fixed 0.2% is meaningless (NSE large caps
move a few bps over tens of events), so the threshold is fitted on training data as the |l| quantile
that makes ~`stat_frac` of events stationary (default 1/3 => roughly balanced classes), then reused
unchanged on validation / test / live data.
"""
import numpy as np


def smoothed_return(mid, k):
    """l_t for every t; NaN where t+k exceeds the series."""
    mid = np.asarray(mid, dtype=np.float64)
    n = len(mid)
    cs = np.concatenate([[0.0], np.cumsum(mid)])
    out = np.full(n, np.nan)
    if n > k:
        t = np.arange(n - k)
        out[t] = (cs[t + k + 1] - cs[t + 1]) / k / mid[t] - 1.0
    return out


def fit_threshold(returns_list, stat_frac=1 / 3):
    r = np.concatenate([x[~np.isnan(x)] for x in returns_list])
    return float(np.quantile(np.abs(r), stat_frac))


def to_labels(ret, thr):
    y = np.full(len(ret), -1, dtype=np.int64)
    ok = ~np.isnan(ret)
    y[ok] = 1
    y[ok & (ret > thr)] = 0
    y[ok & (ret < -thr)] = 2
    return y
