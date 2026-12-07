"""
Task 1: inexpensive baselines under two label protocols (validation only; test never touched).

Protocols (both: train days 1-6, val day 7, windows inside stock x day segments, conservative purge):
  realigned : shipped FI-2010 labels read from row t+s (current corrected protocol)
  forward   : labels recomputed from stored mid-prices, l_t = mean(mid[t+1..t+k])/mid[t] - 1 (strictly
              forward), threshold fitted on training windows only
Predictors (all fitted on training windows only; same eligible windows for every predictor within a protocol):
  majority, persistence (last-row move), Markov (2nd order on last two row moves; argmax and prior-corrected),
  balanced logistic regression, small balanced gradient-boosted trees (HistGradientBoosting).

    .venv/bin/python scripts/diagnostics/baselines.py
Writes results/diagnostics/baselines.json, baselines.csv, baselines.md
"""
import csv
import json
import os
import sys
import time
import warnings

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from minrnn.protocols import LABEL_ROW_K, load_day_segments, load_fi2010_protocol  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import confusion_matrix, f1_score, matthews_corrcoef, precision_recall_fscore_support  # noqa: E402

OUT = os.path.join(ROOT, "results", "diagnostics")
T = 100
HS = [10, 20, 50, 100]
warnings.filterwarnings("ignore")


def metrics(y, p):
    pc, rc, fc, _ = precision_recall_fscore_support(y, p, labels=[0, 1, 2], zero_division=0)
    cm = confusion_matrix(y, p, labels=[0, 1, 2])
    return {"accuracy": float(np.mean(y == p)), "macro_f1": float(f1_score(y, p, average="macro")),
            "mcc": float(matthews_corrcoef(y, p)) if len(np.unique(p)) > 1 else 0.0,
            "f1_up": float(fc[0]), "f1_stat": float(fc[1]), "f1_down": float(fc[2]),
            "precision": pc.tolist(), "recall": rc.tolist(),
            "up_to_down": int(cm[0, 2]), "down_to_up": int(cm[2, 0]),
            "up_correct": int(cm[0, 0]), "down_correct": int(cm[2, 2]),
            "pred_share_stat": float(np.mean(p == 1)), "confusion": cm.tolist()}


def window_features(split, mu, sd, lags=20):
    """Causal features from rows <= t of each window."""
    X = split.X.numpy().astype(np.float64) * sd + mu
    ends = split.index.numpy() + T - 1
    ap, av, bp, bv = X[:, 0::4], X[:, 1::4], X[:, 2::4], X[:, 3::4]
    mid = 0.5 * (ap[:, 0] + bp[:, 0])
    lr = np.zeros_like(mid)
    lr[1:] = np.log(mid[1:] / mid[:-1]) * 1e4
    R = np.stack([lr[ends - o] for o in range(lags)], 1)          # o = 0: move into row t
    imb = [((bv[ends, :L].sum(1) - av[ends, :L].sum(1)) / (bv[ends, :L].sum(1) + av[ends, :L].sum(1) + 1e-12))
           for L in (1, 3, 5, 10)]
    spread = (ap[ends, 0] - bp[ends, 0]) / mid[ends] * 1e4
    F = np.column_stack([np.sign(R) * np.log1p(np.abs(R)), *imb, spread])
    return F, np.sign(R[:, 0]).astype(int), np.sign(R[:, 1]).astype(int)


def main():
    os.makedirs(OUT, exist_ok=True)
    segs = load_day_segments(os.path.join(ROOT, "data_official", "day_segments.json"))
    res, rows = {"note": "validation (day 7) only; all fitting on training windows (days 1-6)"}, []
    for h in HS:
        res[str(h)] = {}
        labels_by_proto = {}
        for proto in ("realigned", "forward"):
            t0 = time.time()
            trn, val, _tst, info = load_fi2010_protocol(os.path.join(ROOT, "data", "fi2010"), h, T, "days6_7_8-10",
                                                        purge="conservative", day_segments=segs,
                                                        label_alignment=proto)
            ytr = trn.labels[trn.index].numpy()
            yva = val.labels[val.index].numpy()
            labels_by_proto[proto] = (val.index.numpy(), yva)
            Ftr, d0tr, d1tr = window_features(trn, info["mu"], info["sd"])
            Fva, d0va, d1va = window_features(val, info["mu"], info["sd"])
            pi = np.bincount(ytr, minlength=3) / len(ytr)
            preds = {}
            preds["majority"] = np.full(len(yva), int(np.argmax(pi)))
            preds["persistence"] = np.where(d0va > 0, 0, np.where(d0va < 0, 2, 1))
            # 2nd-order Markov on last two row moves
            st_tr, st_va = (d0tr + 1) * 3 + (d1tr + 1), (d0va + 1) * 3 + (d1va + 1)
            P = np.ones((9, 3))                                        # Laplace smoothing
            np.add.at(P, (st_tr, ytr), 1)
            P /= P.sum(1, keepdims=True)
            preds["markov2_argmax"] = np.argmax(P[st_va], 1)
            preds["markov2_prior_corrected"] = np.argmax(P[st_va] / pi[None, :], 1)
            # balanced LR and small GBT on causal window features (fit on a training subsample)
            rng = np.random.default_rng(0)
            sel = rng.choice(len(ytr), min(120_000, len(ytr)), replace=False)
            m_, s_ = Ftr[sel].mean(0), Ftr[sel].std(0) + 1e-9
            lr = LogisticRegression(max_iter=1000, class_weight="balanced").fit((Ftr[sel] - m_) / s_, ytr[sel])
            preds["logreg_balanced"] = lr.predict((Fva - m_) / s_)
            gbt = HistGradientBoostingClassifier(max_iter=200, max_depth=4, learning_rate=0.1,
                                                 class_weight="balanced", random_state=0).fit(Ftr[sel], ytr[sel])
            preds["gbt_balanced_small"] = gbt.predict(Fva)
            out = {"n_train": int(len(ytr)), "n_val": int(len(yva)),
                   "val_class_mix": (np.bincount(yva, minlength=3) / len(yva)).round(4).tolist(),
                   "train_class_mix": pi.round(4).tolist(),
                   "forward_k_rows": info.get("forward_k_rows"), "forward_threshold": info.get("forward_threshold"),
                   "markov2_P(y|last,prev)": P.round(3).tolist(),
                   "predictors": {k: metrics(yva, v) for k, v in preds.items()}}
            res[str(h)][proto] = out
            for k, m in out["predictors"].items():
                rows.append([h, proto, k, out["n_val"], round(m["accuracy"], 4), round(m["macro_f1"], 4),
                             round(m["mcc"], 4), round(m["f1_up"], 4), round(m["f1_stat"], 4), round(m["f1_down"], 4),
                             m["up_to_down"], m["down_to_up"], m["up_correct"], m["down_correct"],
                             round(m["pred_share_stat"], 3)])
            print(f"h={h} {proto}: n_val={len(yva)} mix={out['val_class_mix']} ({time.time()-t0:.0f}s) " +
                  " ".join(f"{k}={m['macro_f1']:.3f}/{m['mcc']:.3f}" for k, m in out["predictors"].items()), flush=True)
        (ia, ya), (ib, yb) = labels_by_proto["realigned"], labels_by_proto["forward"]
        same = np.intersect1d(ia, ib)
        ma, mb = np.isin(ia, same), np.isin(ib, same)
        res[str(h)]["realigned_vs_forward_val_label_agreement"] = float(np.mean(ya[ma] == yb[mb]))
        res[str(h)]["same_eligible_windows_across_protocols"] = bool(np.array_equal(ia, ib))
    with open(os.path.join(OUT, "baselines.json"), "w") as f:
        json.dump(res, f, indent=1)
    hdr = ["horizon", "labels", "predictor", "n_val", "accuracy", "macro_f1", "mcc", "f1_up", "f1_stat", "f1_down",
           "up_to_down", "down_to_up", "up_correct", "down_correct", "pred_share_stat"]
    with open(os.path.join(OUT, "baselines.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(hdr)
        w.writerows(rows)
    md = ["# Baselines, validation day 7 (train days 1-6), realigned vs forward labels", "",
          "| h | labels | predictor | acc | macro-F1 | MCC | F1 up/stat/down | U→D | D→U | share stat |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[4]:.3f} | {r[5]:.3f} | {r[6]:.3f} | {r[7]:.2f}/{r[8]:.2f}/{r[9]:.2f} | "
                  f"{r[10]} | {r[11]} | {r[14]:.2f} |")
    md += ["", "Label agreement realigned vs forward (validation): " +
           ", ".join(f"h={h}: {res[str(h)]['realigned_vs_forward_val_label_agreement']:.3f}" for h in HS)]
    with open(os.path.join(OUT, "baselines.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
