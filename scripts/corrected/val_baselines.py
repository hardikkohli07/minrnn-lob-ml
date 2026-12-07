"""
Validation-only baselines for the corrected FI-2010 protocol (horizon 10), plus per-class diagnostics of
the latest saved minLSTM / minGRU checkpoints.  CPU only, so the GPU training runs are not disturbed.
The test split is never evaluated here.

    .venv/bin/python scripts/corrected/val_baselines.py
Writes results/_archive_historical/corrected_k10_s0/val_baselines.json and val_baselines.md
"""
import json
import os
import shutil
import sys
import tempfile
import warnings

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from minrnn.models import build_model, set_inference_mode  # noqa: E402
from minrnn.protocols import load_day_segments, load_fi2010_protocol  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,  # noqa: E402
                             matthews_corrcoef, precision_recall_fscore_support)

H, T = 10, 100
OUT = os.path.join(ROOT, "results", "_archive_historical", "corrected_k10_s0")
NAMES = ["up", "stationary", "down"]
warnings.filterwarnings("ignore")
torch.set_num_threads(4)


def report(y, p):
    pc, rc, fc, sup = precision_recall_fscore_support(y, p, labels=[0, 1, 2], zero_division=0)
    cm = confusion_matrix(y, p, labels=[0, 1, 2])
    pred_dir = np.isin(p, [0, 2])
    return {"accuracy": float(accuracy_score(y, p)), "macro_f1": float(f1_score(y, p, average="macro")),
            "mcc": float(matthews_corrcoef(y, p)) if len(np.unique(p)) > 1 else 0.0,
            "per_class": {n: {"precision": float(pc[i]), "recall": float(rc[i]), "f1": float(fc[i]),
                              "support": int(sup[i])} for i, n in enumerate(NAMES)},
            "confusion_rows_true_cols_pred": cm.tolist(),
            "pred_share": {n: float(np.mean(p == i)) for i, n in enumerate(NAMES)},
            "directional_macro_f1_up_down": float((fc[0] + fc[2]) / 2),
            "sign_accuracy_when_predicting_move_on_true_moves": float(
                np.mean(p[pred_dir & np.isin(y, [0, 2])] == y[pred_dir & np.isin(y, [0, 2])]))
            if np.any(pred_dir & np.isin(y, [0, 2])) else None}


def random_baseline(y, probs, n_rep=50, seed=0):
    rng = np.random.default_rng(seed)
    accs, f1s = [], []
    for _ in range(n_rep):
        p = rng.choice(3, size=len(y), p=probs)
        accs.append(accuracy_score(y, p))
        f1s.append(f1_score(y, p, average="macro"))
    q = np.bincount(y, minlength=3) / len(y)
    return {"accuracy_mean": float(np.mean(accs)), "accuracy_std": float(np.std(accs)),
            "accuracy_expected_analytic": float(np.dot(q, probs)),
            "macro_f1_mean": float(np.mean(f1s)), "macro_f1_std": float(np.std(f1s)), "repetitions": n_rep,
            "probabilities": [float(x) for x in probs]}


def raw_windows_features(split, mu, sd, lags=20):
    """Hand-made features from each window (rows <= t only): past mid log-returns and order-book imbalance."""
    X = split.X.numpy() * sd + mu                       # undo z-score -> DecPre LOB values
    ends = split.index.numpy() + T - 1
    ap, av, bp, bv = X[:, 0::4], X[:, 1::4], X[:, 2::4], X[:, 3::4]
    mid = 0.5 * (ap[:, 0] + bp[:, 0])
    lr = np.zeros_like(mid)
    lr[1:] = np.log(mid[1:] / mid[:-1]) * 1e4          # bps; row t-1 -> t (never crosses a window start
    feats = [lr[ends - o] for o in range(lags)]         # because windows lie inside one segment and
    def imb(a, b):                                      # ends - lags + 1 >= window start)
        return (b - a) / (a + b + 1e-12)
    for L in (1, 3, 5, 10):
        feats.append(imb(av[ends, :L].sum(1), bv[ends, :L].sum(1)))
    spread = (ap[ends, 0] - bp[ends, 0]) / mid[ends] * 1e4
    feats.append(spread)
    F = np.stack(feats, 1)
    F[:, :lags] = np.sign(F[:, :lags]) * np.log1p(np.abs(F[:, :lags]))
    return F, lr[ends], lr


def last_nonzero_direction(lr, ends, T):
    out = np.ones(len(ends), np.int64)                  # stationary if no move inside the window
    for i, e in enumerate(ends):
        seg = lr[e - T + 2:e + 1]
        nz = np.nonzero(seg)[0]
        if len(nz):
            out[i] = 0 if seg[nz[-1]] > 0 else 2
    return out


def eval_checkpoint(path, val):
    with tempfile.TemporaryDirectory() as d:          # copy first: the training process may rewrite it
        cp = os.path.join(d, "ck.pt")
        shutil.copy2(path, cp)
        ck = torch.load(cp, map_location="cpu", weights_only=False)
    c = ck["config"]
    m = build_model(c["model"], n_features=c["n_features"], d_model=c["d_model"], n_layers=c["n_layers"],
                    expansion=c["expansion"], dropout=c["dropout"], use_conv=c["use_conv"], use_mlp=c["use_mlp"])
    m.load_state_dict(ck["model_state"])
    set_inference_mode(m, "parallel")
    m.eval()
    preds, ys = [], []
    with torch.no_grad():
        for xb, yb in val.batches(1024, False, "cpu"):
            preds.append(m(xb).argmax(-1))
            ys.append(yb)
    p, y = torch.cat(preds).numpy(), torch.cat(ys).numpy()
    r = report(y, p)
    r.update({"checkpoint_epoch": int(ck["epoch"]), "stored_val_f1": float(ck["val_f1"]),
              "mu_matches_loader": None})
    return r, ck


def main():
    segs = load_day_segments(os.path.join(ROOT, "data_official", "day_segments.json"))
    trn, val, _tst, info = load_fi2010_protocol(os.path.join(ROOT, "data", "fi2010"), H, T, "days6_7_8-10",
                                                purge="conservative", day_segments=segs,
                                                label_alignment="realigned")
    mu, sd = info["mu"], info["sd"]
    ytr = trn.labels[trn.index].numpy()
    yva = val.labels[val.index].numpy()
    prior_tr = np.bincount(ytr, minlength=3) / len(ytr)
    res = {"protocol": "days6_7_8-10, realigned labels, conservative purge, horizon 10, window 100",
           "n_val_windows": int(len(yva)), "n_train_windows": int(len(ytr)),
           "class_distribution": {
               "validation_counts": dict(zip(NAMES, np.bincount(yva, minlength=3).tolist())),
               "validation_fractions": dict(zip(NAMES, (np.bincount(yva, minlength=3) / len(yva)).round(4).tolist())),
               "train_fractions": dict(zip(NAMES, prior_tr.round(4).tolist()))},
           "baselines": {}}
    B = res["baselines"]
    maj = int(np.argmax(prior_tr))
    B["majority_class (train majority = stationary)"] = report(yva, np.full(len(yva), maj))
    B["uniform_random"] = random_baseline(yva, np.ones(3) / 3)
    B["class_prior_random (train prior)"] = random_baseline(yva, prior_tr)

    Ftr, last_tr, lr_tr = raw_windows_features(trn, mu, sd)
    Fva, last_va, lr_va = raw_windows_features(val, mu, sd)
    pers = np.where(last_va > 0, 0, np.where(last_va < 0, 2, 1))
    B["persistence_last_row_move (t-1 -> t; no move = stationary)"] = report(yva, pers)
    ends_va = val.index.numpy() + T - 1
    B["persistence_last_nonzero_move_in_window"] = report(yva, last_nonzero_direction(lr_va, ends_va, T))

    rng = np.random.default_rng(0)
    sel = rng.choice(len(ytr), min(120_000, len(ytr)), replace=False)
    for name, cw in (("logistic_regression (20 past mid returns + imbalance L1/3/5/10 + spread)", None),
                     ("logistic_regression_class_balanced", "balanced")):
        clf = LogisticRegression(max_iter=1000, class_weight=cw)
        mu_f, sd_f = Ftr[sel].mean(0), Ftr[sel].std(0) + 1e-9
        clf.fit((Ftr[sel] - mu_f) / sd_f, ytr[sel])
        r = report(yva, clf.predict((Fva - mu_f) / sd_f))
        r["fit"] = f"{len(sel)} random training windows; feature scaling fitted on training windows"
        B[name] = r

    res["models_latest_checkpoint"] = {}
    for tag in ("minlstm_no_mlp", "mingru_no_mlp"):
        p = os.path.join(OUT, f"{tag}.pt")
        if os.path.exists(p):
            r, ck = eval_checkpoint(p, val)
            r["mu_matches_loader"] = bool(np.allclose(ck["mu"], mu) and np.allclose(ck["sd"], sd))
            res["models_latest_checkpoint"][tag] = r
    with open(os.path.join(OUT, "val_baselines.json"), "w") as f:
        json.dump(res, f, indent=1)

    # markdown summary
    rows = []
    def line(n, r):
        if "accuracy_mean" in r:
            return f"| {n} | {r['accuracy_mean']:.4f} ± {r['accuracy_std']:.4f} | {r['macro_f1_mean']:.4f} ± {r['macro_f1_std']:.4f} | – | – | – |"
        pc = r["per_class"]
        return (f"| {n} | {r['accuracy']:.4f} | {r['macro_f1']:.4f} | {r['mcc']:.4f} | "
                f"{r['directional_macro_f1_up_down']:.4f} | {r['pred_share']['stationary']:.3f} |")
    rows.append("| Predictor (validation, day 7) | Accuracy | Macro-F1 | MCC | Up/Down mean F1 | Share predicted stationary |")
    rows.append("|---|---|---|---|---|---|")
    for n, r in B.items():
        rows.append(line(n, r))
    for n, r in res["models_latest_checkpoint"].items():
        rows.append(line(f"**{n}** (best-val checkpoint, epoch {r['checkpoint_epoch']})", r))
    md = ["# Validation baselines, corrected protocol, horizon 10", "",
          f"Validation windows: {len(yva):,}. Class mix (up/stationary/down): "
          + ", ".join(f"{k} {v}" for k, v in res["class_distribution"]["validation_fractions"].items()), "",
          *rows, ""]
    for n, r in list(res["models_latest_checkpoint"].items()) + [
            ("logistic_regression", B["logistic_regression (20 past mid returns + imbalance L1/3/5/10 + spread)"])]:
        md.append(f"## {n}")
        md.append("| class | precision | recall | F1 | support |")
        md.append("|---|---|---|---|---|")
        for c, v in r["per_class"].items():
            md.append(f"| {c} | {v['precision']:.4f} | {v['recall']:.4f} | {v['f1']:.4f} | {v['support']} |")
        md.append("")
        md.append("Confusion (rows true up/stat/down, cols predicted): `" + str(r["confusion_rows_true_cols_pred"]) + "`")
        md.append("")
    with open(os.path.join(OUT, "val_baselines.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
