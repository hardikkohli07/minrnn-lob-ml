"""
Task 4B (step 1): inexpensive classifiers across feature sets and history lengths, VALIDATION ONLY.

Protocol: days6_7_8-10 family with rolling folds (train days 1..k, validate day k+1), forward labels,
conservative purge, identical eligible windows for every feature set / history / classifier within a fold.
Feature sets: raw (F0), f1, f2, f3 (per-row, z-scored with training-only statistics).
History given to the classifier (information availability, controlled explicitly):
  H0   : features of row t only
  H20  : sparse lag stack of rows t, t-1, t-2, t-5, t-10, t-19 (6 x d)
  H100 : window summaries over rows t-99..t: last row, mean, std, mean of the last 10 rows (4 x d)
Classifiers (standard unweighted losses, matching the provisional CE choice):
  GBT (HistGradientBoosting, 200 trees, depth 4), MLP (64-64, early stopping on a training-only split),
  multinomial logistic regression.  All fitted on at most 100,000 random training windows (seed 0).
Decision rule: argmax, and cross-fitted per-class offsets on log-probabilities (same grid and stock folds as
scripts/diagnostics/fair_baselines.py). Also reports validation NLL (probability quality).

    .venv/bin/python scripts/features/cheap_classifiers.py --horizon 10 --folds 6 5 4 3
Writes results/features/cheap_h{H}.csv and cheap_h{H}.json (appends fold by fold, resumable).
"""
import argparse
import csv
import json
import os
import sys
import time
import warnings

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "diagnostics"))
from fair_baselines import best_offsets, conf, full_metrics  # noqa: E402
from minrnn.protocols import load_day_segments, load_fi2010_protocol  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402

OUT = os.path.join(ROOT, "results", "features")
T = 100
LAGS = (0, 1, 2, 5, 10, 19)
warnings.filterwarnings("ignore")


def history_features(X, ends, mode):
    if mode == "H0":
        return X[ends]
    if mode == "H20":
        return np.concatenate([X[ends - l] for l in LAGS], 1)
    cs = np.concatenate([np.zeros((1, X.shape[1])), np.cumsum(X, 0, dtype=np.float64)])
    cs2 = np.concatenate([np.zeros((1, X.shape[1])), np.cumsum(X.astype(np.float64) ** 2, 0)])
    lo = ends - T + 1
    mean = (cs[ends + 1] - cs[lo]) / T
    std = np.sqrt(np.maximum((cs2[ends + 1] - cs2[lo]) / T - mean ** 2, 0))
    mean10 = (cs[ends + 1] - cs[ends - 9]) / 10
    return np.concatenate([X[ends], mean, std, mean10], 1).astype(np.float32)


def classifiers():
    return {
        "GBT": lambda: HistGradientBoostingClassifier(max_iter=200, max_depth=4, learning_rate=0.1, random_state=0),
        "MLP": lambda: MLPClassifier(hidden_layer_sizes=(64, 64), early_stopping=True, validation_fraction=0.1,
                                     max_iter=60, n_iter_no_change=5, random_state=0),
        "LR": lambda: LogisticRegression(max_iter=500),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--folds", type=int, nargs="+", default=[6, 5, 4, 3], help="k = last training day")
    ap.add_argument("--sets", nargs="+", default=["raw", "f1", "f2", "f3"])
    ap.add_argument("--hist", nargs="+", default=["H0", "H20", "H100"])
    ap.add_argument("--clf", nargs="+", default=["GBT", "MLP", "LR"])
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    segs = load_day_segments(os.path.join(ROOT, "data_official", "day_segments.json"))
    csv_path = os.path.join(OUT, f"cheap_h{a.horizon}.csv")
    json_path = os.path.join(OUT, f"cheap_h{a.horizon}.json")
    done = set()
    if os.path.exists(csv_path):
        for r in csv.DictReader(open(csv_path)):
            done.add((int(r["train_last_day"]), r["features"], r["history"], r["classifier"]))
    allres = json.load(open(json_path)) if os.path.exists(json_path) else {}
    new = not os.path.exists(csv_path)
    fcsv = open(csv_path, "a", newline="")
    w = csv.writer(fcsv)
    if new:
        w.writerow(["horizon", "train_last_day", "val_day", "features", "history", "classifier", "n_features_in",
                    "n_train_fit", "n_val", "val_nll", "argmax_macro_f1", "argmax_mcc", "thr_macro_f1", "thr_mcc",
                    "thr_accuracy", "thr_f1_up", "thr_f1_stat", "thr_f1_down", "thr_pred_stat", "fit_sec"])
    CL = classifiers()
    for k in a.folds:
        yv = None
        for fs in a.sets:
            trn, val, _t, info = load_fi2010_protocol(os.path.join(ROOT, "data", "fi2010"), a.horizon, T,
                                                      "days6_7_8-10", purge="conservative", day_segments=segs,
                                                      label_alignment="forward", feature_set=fs,
                                                      train_last_day=k, val_day=k + 1)
            Xtr, Xva = trn.X.numpy(), val.X.numpy()
            etr, eva = trn.index.numpy() + T - 1, val.index.numpy() + T - 1
            ytr, y = trn.labels[trn.index].numpy(), val.labels[val.index].numpy()
            if yv is None:
                yv, eva0 = y, eva
                stock = np.full(len(eva), -1)
                for s_, seg in enumerate(info["segments"]["val"]):
                    stock[(eva >= seg["offset"]) & (eva < seg["offset"] + seg["n_rows"])] = s_
                folds = [(np.isin(stock, [0, 1, 2]), np.isin(stock, [3, 4])),
                         (np.isin(stock, [3, 4]), np.isin(stock, [0, 1, 2]))]
                sel = np.random.default_rng(0).choice(len(ytr), min(100_000, len(ytr)), replace=False)
            assert np.array_equal(y, yv) and np.array_equal(eva, eva0), "eligible windows differ between sets"
            for hm in a.hist:
                Ftr = history_features(Xtr, etr[sel], hm)
                Fva = history_features(Xva, eva, hm)
                for cn in a.clf:
                    if (k, fs, hm, cn) in done:
                        continue
                    t0 = time.time()
                    m = CL[cn]().fit(Ftr, ytr[sel])
                    lp = np.log(np.clip(m.predict_proba(Fva), 1e-12, 1))
                    nll = float(-np.mean(lp[np.arange(len(y)), y]))
                    am = full_metrics(y, lp.argmax(1))
                    p_cf = np.zeros(len(y), int)
                    offs = []
                    for fit, ev in folds:
                        _, bu, bd = best_offsets(lp[fit], y[fit])
                        offs.append((bu, bd))
                        p_cf[ev] = np.argmax(lp[ev] + np.array([bu, 0, bd]), 1)
                    tm = full_metrics(y, p_cf)
                    sec = time.time() - t0
                    row = [a.horizon, k, k + 1, fs, hm, cn, Fva.shape[1], len(sel), len(y), round(nll, 4),
                           round(am["macro_f1"], 4), round(am["mcc"], 4), round(tm["macro_f1"], 4), round(tm["mcc"], 4),
                           round(tm["accuracy"], 4), *[round(tm["per_class"][c]["f1"], 4) for c in ("up", "stationary", "down")],
                           round(tm["prediction_frequency"]["stationary"], 3), round(sec, 1)]
                    w.writerow(row)
                    fcsv.flush()
                    allres[f"k{k}_{fs}_{hm}_{cn}"] = {"argmax": am, "threshold_cross_fitted": tm, "offsets": offs,
                                                     "val_nll": nll, "confusion": tm["confusion_rows_true_cols_pred"]}
                    json.dump(allres, open(json_path, "w"))
                    print(f"h{a.horizon} k{k} {fs:4s} {hm:4s} {cn:3s} dim {Fva.shape[1]:4d} nll {nll:.4f} "
                          f"thrF1 {tm['macro_f1']:.4f} thrMCC {tm['mcc']:.4f} ({sec:.0f}s)", flush=True)
    fcsv.close()


if __name__ == "__main__":
    main()
