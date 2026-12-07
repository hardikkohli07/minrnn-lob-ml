"""Pure helper functions for the FI-2010 data audit (unit-tested in tests/test_data_audit.py)."""
import numpy as np

K_ROWS = {10: 1, 20: 2, 30: 3, 50: 5, 100: 10}      # literature horizon -> stored label-row k
LABEL_ROW = {10: 144, 20: 145, 30: 146, 50: 147, 100: 148}   # 0-based rows in the 149-row text files


# ----------------------------------------------------------------------------- identities
def row_ids(X):
    """Exact identity of every row (byte-level).  X (N, F) -> int64 ids, equal ids == equal bytes."""
    X = np.ascontiguousarray(X)
    v = X.view(np.dtype((np.void, X.dtype.itemsize * X.shape[1]))).ravel()
    _, inv = np.unique(v, return_inverse=True)
    return inv.astype(np.int64)


def window_hashes(ids, T):
    """64-bit polynomial hash of every length-T run of row ids (window i = rows i..i+T-1)."""
    ids = np.asarray(ids, dtype=np.uint64)
    n = len(ids) - T + 1
    if n <= 0:
        return np.zeros(0, np.uint64)
    B = np.uint64(1_000_003)
    h = np.zeros(n, np.uint64)
    with np.errstate(over="ignore"):
        for o in range(T):
            h = h * B + (ids[o:o + n] + np.uint64(1))
    return h


def window_equal(ids_a, ia, ids_b, ib, T):
    return np.array_equal(ids_a[ia:ia + T], ids_b[ib:ib + T])


def longest_shared_run(ids_a, ids_b):
    """Longest run of consecutive rows of A that appear consecutively in B, using ids that are
    unique within both sequences (anchors).  Returns (length, start_a, start_b, n_shared_ids)."""
    ua, ca = np.unique(ids_a, return_counts=True)
    ub, cb = np.unique(ids_b, return_counts=True)
    single_a, single_b = set(ua[ca == 1].tolist()), set(ub[cb == 1].tolist())
    shared = set(ua.tolist()) & set(ub.tolist())
    anchors = single_a & single_b
    pos_b = {v: j for j, v in enumerate(ids_b.tolist()) if v in anchors}
    best, cur, start = (0, -1, -1), 0, None
    prev = None
    for i, v in enumerate(ids_a.tolist()):
        j = pos_b.get(v)
        if j is not None and prev is not None and j == prev + 1:
            cur += 1
        elif j is not None:
            cur, start = 1, (i, j)
        else:
            cur = 0
        prev = j
        if cur > best[0]:
            best = (cur, start[0], start[1])
    return best[0], best[1], best[2], len(shared)


# ----------------------------------------------------------------------------- labels
def smoothed_return(mid, k):
    mid = np.asarray(mid, np.float64)
    n = len(mid)
    cs = np.concatenate([[0.0], np.cumsum(mid)])
    out = np.full(n, np.nan)
    if n > k:
        t = np.arange(n - k)
        out[t] = (cs[t + k + 1] - cs[t + 1]) / k / mid[t] - 1.0
    return out


def shifted(x, s):
    """y[t] = x[t - s]  (s > 0: value computed s rows earlier is placed at t)."""
    y = np.full(len(x), np.nan)
    if s > 0:
        y[s:] = x[:-s]
    elif s < 0:
        y[:s] = x[-s:]
    else:
        y[:] = x
    return y


def classify(r, thr, up=1, stat=2, down=3):
    return np.where(r > thr, up, np.where(r < -thr, down, stat))


def agreement(r, labels, thr):
    ok = ~np.isnan(r)
    return float(np.mean(classify(r[ok], thr) == labels[ok])), int(ok.sum())


def support_interval(k, shift):
    """Rows (relative to t) used by label_t = classify(mean(mid[t-s+1..t-s+k]) / mid[t-s] - 1)."""
    return (-shift, k - shift)


# ----------------------------------------------------------------------------- windows / purge
def windows_in_segments(n, T, breaks=(), purge=0):
    """End rows of all length-T windows inside [0, n) that do not straddle a break and whose label
    row is at least `purge` rows before its segment end."""
    cuts = [0] + sorted(b for b in set(breaks) if 0 < b < n) + [n]
    out = [np.arange(a + T - 1, b - purge) for a, b in zip(cuts[:-1], cuts[1:])]
    return np.concatenate(out).astype(np.int64) if out else np.zeros(0, np.int64)


def crossing_windows(ends, T, boundaries):
    """Boolean mask: window (end row e, rows e-T+1..e) contains a boundary b (rows b-1 and b)."""
    ends = np.asarray(ends)
    m = np.zeros(len(ends), bool)
    for b in boundaries:
        m |= (ends - T + 1 < b) & (ends >= b)
    return m


def support_crosses(ends, support_rows, boundary):
    """Label at row e uses rows up to e + support_rows; True where that reaches `boundary` or beyond."""
    return np.asarray(ends) + support_rows >= boundary


def class_counts(labels):
    labels = np.asarray(labels).astype(np.int64)
    return [int((labels == c).sum()) for c in (0, 1, 2)]


# ----------------------------------------------------------------------------- metrics
def metrics_from_confusion(cm):
    cm = np.asarray(cm, np.float64)
    n = cm.sum()
    tp = np.diag(cm)
    prec = np.divide(tp, cm.sum(0), out=np.zeros(3), where=cm.sum(0) > 0)
    rec = np.divide(tp, cm.sum(1), out=np.zeros(3), where=cm.sum(1) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(3), where=(prec + rec) > 0)
    t, p = cm.sum(1), cm.sum(0)
    c = tp.sum()
    num = c * n - (t * p).sum()
    den = np.sqrt((n ** 2 - (p ** 2).sum()) * (n ** 2 - (t ** 2).sum()))
    mcc = float(num / den) if den > 0 else 0.0
    return {"accuracy": float(c / n), "mcc": mcc, "precision": prec.tolist(), "recall": rec.tolist(),
            "f1": f1.tolist(), "macro_f1": float(f1.mean())}
