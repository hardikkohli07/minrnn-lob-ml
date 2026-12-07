"""
Score the prediction logs against what actually happened (run after the session; labels need k future events).

  python -m live.evaluate_live --preds live_preds/*.csv --ckpt results/nse/model.pt
  python -m live.evaluate_live --preds live_preds/*.csv --horizon 50 --stat-frac 0.333   # no checkpoint

Reports accuracy / macro precision / recall / F1, the confusion matrix, two baselines (always-predict-the-
most-common-class, and past-move persistence), and a block-bootstrap 95% CI for macro-F1.
Label threshold: from the checkpoint if it was trained on NSE data; otherwise fitted on this stream
(the quantile of |smoothed return| giving --stat-frac stationary labels), which defines the labels only,
it does not touch the model.
"""
import argparse
import csv
import glob
from collections import defaultdict
from datetime import datetime

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from minrnn.labels import fit_threshold, smoothed_return, to_labels
from .ticks import IST


def load_segments(paths):
    segs = defaultdict(lambda: {"mid": [], "p": []})
    for pth in paths:
        for r in csv.DictReader(open(pth)):
            ts = float(r["ts_recv"])
            day = datetime.fromtimestamp(ts, IST).strftime("%Y-%m-%d") if ts > 1e9 else "replay"
            s = segs[(r["symbol"], day)]
            s["mid"].append(float(r["mid"]))
            s["p"].append([float(r[c]) if r[c] != "" else np.nan for c in ("p_up", "p_stat", "p_down")])
    return {k: (np.array(v["mid"]), np.array(v["p"])) for k, v in segs.items()}


def past_return(mid, k):
    out = np.full(len(mid), np.nan)
    cs = np.concatenate([[0.0], np.cumsum(mid)])
    t = np.arange(k, len(mid))
    out[t] = mid[t] / ((cs[t] - cs[t - k]) / k) - 1.0
    return out


def macro(y, p):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="macro", zero_division=0)
    return accuracy_score(y, p), pr, rc, f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", nargs="+", required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--horizon", type=int, default=None)
    ap.add_argument("--thr", type=float, default=None)
    ap.add_argument("--stat-frac", type=float, default=1 / 3)
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()

    k, thr = a.horizon, a.thr
    if a.ckpt:
        import torch
        ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        k = k or ck["config"]["horizon"]
        if thr is None and ck["source"] == "nse":
            thr = ck["label_thr"]
    if k is None:
        raise SystemExit("need --horizon or --ckpt")
    paths = [p for pat in a.preds for p in glob.glob(pat)]
    segs = load_segments(paths)
    rets = {key: smoothed_return(m, k) for key, (m, _) in segs.items()}
    if thr is None:                                   # fit per symbol on this stream (defines labels only)
        by = defaultdict(list)
        for (sym, _), r in rets.items():
            by[sym].append(r)
        thr = {sym: fit_threshold(v, a.stat_frac) for sym, v in by.items()}
        thr["__global__"] = fit_threshold(list(rets.values()), a.stat_frac)
        print(f"label thresholds fitted per symbol on this stream (stat_frac={a.stat_frac:.2f})")
    elif not isinstance(thr, dict):
        thr = {"__global__": thr}
    print("label thresholds:", ", ".join(f"{s}={v:.2e}" for s, v in thr.items()))

    Y, P, M, per = [], [], [], {}
    for key, (mid, probs) in segs.items():
        t_sym = thr.get(key[0], thr["__global__"])
        y = to_labels(rets[key], t_sym)
        pr = np.where(np.isnan(probs).any(1), -1, probs.argmax(1))
        mom = to_labels(past_return(mid, k), t_sym)           # persistence: predict the recent move continues
        ok = (y >= 0) & (pr >= 0) & (np.arange(len(mid)) >= k)
        Y.append(y[ok]); P.append(pr[ok]); M.append(mom[ok])
        if ok.sum() > 50:
            per[key] = (int(ok.sum()), macro(y[ok], pr[ok])[3])
    y, p, mo = map(np.concatenate, (Y, P, M))
    if len(y) == 0:
        raise SystemExit("no scored events with known outcomes yet (need > T + k events per symbol)")
    maj = np.full_like(y, np.bincount(y, minlength=3).argmax())

    print(f"\nevents scored: {len(y):,}   horizon k={k}   class shares up/stat/down = "
          + "/".join(f"{x:.3f}" for x in np.bincount(y, minlength=3) / len(y)))
    print(f"{'':22s}{'acc':>8s}{'prec':>8s}{'rec':>8s}{'macro-F1':>10s}")
    for name, pp in (("model", p), ("majority-class", maj), ("persistence", mo)):
        acc, pr_, rc, f1 = macro(y, pp)
        print(f"{name:22s}{acc:8.3f}{pr_:8.3f}{rc:8.3f}{f1:10.3f}")
    print("\nconfusion (rows = true up/stat/down, cols = predicted):")
    print(confusion_matrix(y, p, labels=[0, 1, 2]))

    rng = np.random.default_rng(0)
    B = max(500, 5 * k)
    nb = max(1, len(y) // B)
    fs = []
    for _ in range(a.boot):
        pick = rng.integers(0, nb, nb)
        ix = np.concatenate([np.arange(i * B, min((i + 1) * B, len(y))) for i in pick])
        fs.append(f1_score(y[ix], p[ix], average="macro", zero_division=0))
    lo, hi = np.percentile(fs, [2.5, 97.5])
    base = f1_score(y, maj, average="macro", zero_division=0)
    print(f"\nmodel macro-F1 95% block-bootstrap CI: [{lo:.3f}, {hi:.3f}]  (majority baseline {base:.3f})")
    if lo > base:
        print("-> above the majority baseline beyond sampling noise on this data (not a profitability claim).")
    else:
        print("-> NOT distinguishable from the do-nothing baseline on this data.")
    print("\nper symbol/day macro-F1:")
    for key, (n, f1) in sorted(per.items()):
        print(f"  {key[0]:12s} {key[1]}  n={n:7d}  F1={f1:.3f}")


if __name__ == "__main__":
    main()
