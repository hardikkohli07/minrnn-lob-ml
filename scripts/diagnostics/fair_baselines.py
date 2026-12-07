"""
Task 3B: fair comparison of decision-threshold optimisation across predictors (VALIDATION ONLY).

Protocol: days6_7_8-10, forward labels, horizon 10, conservative purge (identical eligible windows for every
predictor). Predictors: 4 minGRU-no-MLP losses (results/classweight_k10_s0_forward), small GBT (balanced and
unweighted), 2nd-order Markov.  GBT / Markov are fitted on training windows only.

Decision-threshold optimisation (changes decisions, not probabilities):
  y_hat = argmax_c (s_c + b_c), s = log class probabilities (minGRU: log-softmax of logits; identical decisions
  to raw logits), b_stat = 0, (b_up, b_down) on the SAME grid as scripts/corrected/logit_adjust.py
  (-1.00 .. 3.00 step 0.05, 81 x 81 = 6,561 candidates), chosen to maximise macro-F1 on the fitting fold.
  Folds = the same validation stocks as before: fit {0,1,2} -> predict {3,4}, fit {3,4} -> predict {0,1,2}.
  The two held-out halves are pooled into one cross-fitted prediction for all validation windows.

Probability calibration (changes probabilities, not decisions): temperature scaling (Guo et al., ICML 2017),
T fitted by NLL on the fitting fold, applied to the other fold (same folds). Reported with NLL, multiclass Brier
score and top-label ECE (15 bins). Temperature scaling never changes the argmax, so it cannot move macro-F1.

    .venv/bin/python scripts/diagnostics/fair_baselines.py
Writes results/diagnostics/fair_baselines.json and fair_baselines.md
"""
import json
import os
import sys
import warnings

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(ROOT, "scripts", "corrected"))
from baselines import window_features  # noqa: E402
from logit_adjust import logits_of  # noqa: E402
from minrnn.protocols import load_day_segments, load_fi2010_protocol  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

OUT = os.path.join(ROOT, "results", "diagnostics")
RUNS = os.path.join(ROOT, "results", "classweight_k10_s0_forward")
T, H = 100, 10
GRID = np.round(np.arange(-1.0, 3.0001, 0.05), 3)
NAMES = ["up", "stationary", "down"]
warnings.filterwarnings("ignore")
torch.set_num_threads(6)


def conf(y, p):
    return np.bincount(y * 3 + p, minlength=9).reshape(3, 3)


def macro_f1_cm(cm):
    tp = np.diag(cm).astype(float)
    den = cm.sum(0) + cm.sum(1)
    return float(np.mean(np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)))


def full_metrics(y, p):
    cm = conf(y, p).astype(float)
    n, tp = cm.sum(), np.diag(cm)
    prec = np.divide(tp, cm.sum(0), out=np.zeros(3), where=cm.sum(0) > 0)
    rec = np.divide(tp, cm.sum(1), out=np.zeros(3), where=cm.sum(1) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(3), where=(prec + rec) > 0)
    t, q = cm.sum(1), cm.sum(0)
    den = np.sqrt((n ** 2 - (q ** 2).sum()) * (n ** 2 - (t ** 2).sum()))
    mcc = float((tp.sum() * n - (t * q).sum()) / den) if den > 0 else 0.0
    return {"accuracy": float(tp.sum() / n), "macro_f1": float(f1.mean()), "mcc": mcc,
            "per_class": {c: {"precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1[i])}
                          for i, c in enumerate(NAMES)},
            "confusion_rows_true_cols_pred": cm.astype(int).tolist(),
            "prediction_frequency": {c: float(q[i] / n) for i, c in enumerate(NAMES)}}


def best_offsets(s, y):
    best = (-1.0, 0.0, 0.0)
    for bu in GRID:
        su = s[:, 0] + bu
        for bd in GRID:
            p = np.argmax(np.stack([su, s[:, 1], s[:, 2] + bd], 1), 1)
            f = macro_f1_cm(conf(y, p))
            if f > best[0]:
                best = (f, float(bu), float(bd))
    return best


def log_softmax(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def calib_metrics(logp, y, bins=15):
    p = np.exp(logp)
    nll = float(-np.mean(logp[np.arange(len(y)), y]))
    brier = float(np.mean(((p - np.eye(3)[y]) ** 2).sum(1)))
    conf_, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        m = (conf_ > a) & (conf_ <= b)
        if m.any():
            ece += m.mean() * abs(np.mean(pred[m] == y[m]) - conf_[m].mean())
    return {"nll": nll, "brier": brier, "ece_top_label_15bins": float(ece)}


def fit_temperature(logp, y):
    f = lambda t: -np.mean(log_softmax(logp / t)[np.arange(len(y)), y])  # noqa: E731
    return float(minimize_scalar(f, bounds=(0.05, 20), method="bounded").x)


def main():
    segs = load_day_segments(os.path.join(ROOT, "data_official", "day_segments.json"))
    trn, val, _t, info = load_fi2010_protocol(os.path.join(ROOT, "data", "fi2010"), H, T, "days6_7_8-10",
                                              purge="conservative", day_segments=segs, label_alignment="forward")
    ytr = trn.labels[trn.index].numpy()
    y = val.labels[val.index].numpy()
    ends = val.index.numpy() + T - 1
    stock = np.full(len(ends), -1)
    for s_, seg in enumerate(info["segments"]["val"]):
        stock[(ends >= seg["offset"]) & (ends < seg["offset"] + seg["n_rows"])] = s_
    assert np.all(stock >= 0)
    folds = [(np.isin(stock, [0, 1, 2]), np.isin(stock, [3, 4])), (np.isin(stock, [3, 4]), np.isin(stock, [0, 1, 2]))]

    # ---- scores (log class probabilities) on the identical validation windows
    S = {}
    for loss in ("ce", "ce_isqrt", "ce_inv", "logit_adjusted"):
        ck = torch.load(os.path.join(RUNS, f"mingru_no_mlp_{loss}.pt"), map_location="cpu", weights_only=False)
        z, yy = logits_of(ck, val)
        assert np.array_equal(yy, y)
        S[f"minGRU_{loss}"] = log_softmax(z)
        print("logits", loss, flush=True)
    Ftr, d0tr, d1tr = window_features(trn, info["mu"], info["sd"])
    Fva, d0va, d1va = window_features(val, info["mu"], info["sd"])
    rng = np.random.default_rng(0)
    sel = rng.choice(len(ytr), min(120_000, len(ytr)), replace=False)       # same subsample as baselines.py
    for name, cw in (("GBT_balanced", "balanced"), ("GBT_unweighted", None)):
        g = HistGradientBoostingClassifier(max_iter=200, max_depth=4, learning_rate=0.1, class_weight=cw,
                                           random_state=0).fit(Ftr[sel], ytr[sel])
        S[name] = np.log(np.clip(g.predict_proba(Fva), 1e-12, 1))
    st_tr, st_va = (d0tr + 1) * 3 + (d1tr + 1), (d0va + 1) * 3 + (d1va + 1)
    P = np.ones((9, 3))
    np.add.at(P, (st_tr, ytr), 1)
    P /= P.sum(1, keepdims=True)
    S["Markov2"] = np.log(P[st_va])

    res = {"protocol": "days6_7_8-10, forward labels, h=10, conservative purge; validation day 7 only",
           "n_val": int(len(y)), "val_class_mix": dict(zip(NAMES, (np.bincount(y, minlength=3) / len(y)).round(4).tolist())),
           "folds": "fit stocks {0,1,2} -> predict {3,4}; fit {3,4} -> predict {0,1,2}; held-out halves pooled",
           "offset_grid": "b_stat=0; b_up, b_down in -1.00..3.00 step 0.05 (6,561 candidates); objective macro-F1",
           "predictors": {}}
    for name, s in S.items():
        p_cf = np.zeros(len(y), int)
        offs, lp_ts = [], np.zeros_like(s)
        for fit, ev in folds:
            _, bu, bd = best_offsets(s[fit], y[fit])
            offs.append({"b_up": bu, "b_down": bd})
            p_cf[ev] = np.argmax(s[ev] + np.array([bu, 0.0, bd]), 1)
            Tt = fit_temperature(s[fit], y[fit])
            offs[-1]["temperature"] = Tt
            lp_ts[ev] = log_softmax(s[ev] / Tt)
        r = {"argmax": full_metrics(y, s.argmax(1)),
             "threshold_optimised_cross_fitted": full_metrics(y, p_cf),
             "fold_parameters": offs,
             "calibration": {"raw": calib_metrics(s, y), "temperature_scaled_cross_fitted": calib_metrics(lp_ts, y),
                             "argmax_unchanged_by_temperature": bool(np.array_equal(lp_ts.argmax(1), s.argmax(1)))}}
        res["predictors"][name] = r
        a, t = r["argmax"], r["threshold_optimised_cross_fitted"]
        print(f"{name}: argmax F1 {a['macro_f1']:.4f} MCC {a['mcc']:.4f} | thr-opt F1 {t['macro_f1']:.4f} "
              f"MCC {t['mcc']:.4f} acc {t['accuracy']:.4f} | offsets {offs}", flush=True)
    with open(os.path.join(OUT, "fair_baselines.json"), "w") as f:
        json.dump(res, f, indent=1)

    L = ["# Fair comparison: identical cross-fitted decision-threshold optimisation (validation day 7)", "",
         f"{len(y):,} validation windows (forward labels, h = 10); class mix {res['val_class_mix']}.",
         "Offsets fitted on 3 stocks, applied to the other 2 (both ways), held-out predictions pooled.", "",
         "## Decision-threshold optimisation (cross-fitted)", "",
         "| predictor | argmax F1 / MCC | thr-opt acc | thr-opt macro-F1 | thr-opt MCC | F1 up/stat/down | P up/stat/down | R up/stat/down | predicted u/s/d | offsets (b_up, b_down) per fold |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in res["predictors"].items():
        a, t = r["argmax"], r["threshold_optimised_cross_fitted"]
        pc = t["per_class"]
        f = lambda k: "/".join(f"{pc[c][k]:.3f}" for c in NAMES)  # noqa: E731
        L.append(f"| {name} | {a['macro_f1']:.3f} / {a['mcc']:.3f} | {t['accuracy']:.3f} | {t['macro_f1']:.4f} | "
                 f"{t['mcc']:.4f} | {f('f1')} | {f('precision')} | {f('recall')} | "
                 + "/".join(f"{t['prediction_frequency'][c]:.2f}" for c in NAMES) + " | "
                 + "; ".join(f"({o['b_up']:+.2f}, {o['b_down']:+.2f})" for o in r["fold_parameters"]) + " |")
    L += ["", "Confusion matrices after threshold optimisation (rows true up/stat/down, cols predicted):", ""]
    for name, r in res["predictors"].items():
        L.append(f"- {name}: `{r['threshold_optimised_cross_fitted']['confusion_rows_true_cols_pred']}`")
    L += ["", "## Probability calibration (temperature scaling, cross-fitted) — separate from thresholds", "",
          "| predictor | NLL raw → TS | Brier raw → TS | ECE raw → TS | T per fold | argmax unchanged |", "|---|---|---|---|---|---|"]
    for name, r in res["predictors"].items():
        c = r["calibration"]
        L.append(f"| {name} | {c['raw']['nll']:.4f} → {c['temperature_scaled_cross_fitted']['nll']:.4f} | "
                 f"{c['raw']['brier']:.4f} → {c['temperature_scaled_cross_fitted']['brier']:.4f} | "
                 f"{c['raw']['ece_top_label_15bins']:.4f} → {c['temperature_scaled_cross_fitted']['ece_top_label_15bins']:.4f} | "
                 + ", ".join(f"{o['temperature']:.2f}" for o in r["fold_parameters"]) + f" | {c['argmax_unchanged_by_temperature']} |")
    with open(os.path.join(OUT, "fair_baselines.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
