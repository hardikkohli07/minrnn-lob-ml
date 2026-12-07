"""
Task 2: analyse the existing seed-0 minGRU / minLSTM (no MLP) checkpoints on VALIDATION only
(corrected protocol, realigned labels, horizon 10). Test is not touched.

    .venv/bin/python scripts/diagnostics/analyse_predictions.py
Writes results/diagnostics/predictions_analysis.json, .md, pr_curves.png, val_logits.npz
"""
import json
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))
from baselines import metrics, window_features  # noqa: E402
from minrnn.models import build_model, set_inference_mode  # noqa: E402
from minrnn.protocols import load_day_segments, load_fi2010_protocol  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve  # noqa: E402

OUT = os.path.join(ROOT, "results", "diagnostics")
RUNS = os.path.join(ROOT, "results", "_archive_historical", "corrected_k10_s0")
T, H = 100, 10
MODELS = ("mingru_no_mlp", "minlstm_no_mlp")
warnings.filterwarnings("ignore")
torch.set_num_threads(6)


def logits(tag, val):
    ck = torch.load(os.path.join(RUNS, f"{tag}.pt"), map_location="cpu", weights_only=False)
    c = ck["config"]
    m = build_model(c["model"], n_features=c["n_features"], d_model=c["d_model"], n_layers=c["n_layers"],
                    expansion=c["expansion"], dropout=c["dropout"], use_conv=c["use_conv"], use_mlp=c["use_mlp"])
    m.load_state_dict(ck["model_state"])
    set_inference_mode(m, "parallel")
    m.eval()
    zs = []
    with torch.no_grad():
        for xb, _ in val.batches(1024, False, "cpu"):
            zs.append(m(xb))
    return torch.cat(zs).numpy().astype(np.float64), int(ck["epoch"])


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    segs = load_day_segments(os.path.join(ROOT, "data_official", "day_segments.json"))
    trn, val, _t, info = load_fi2010_protocol(os.path.join(ROOT, "data", "fi2010"), H, T, "days6_7_8-10",
                                              purge="conservative", day_segments=segs, label_alignment="realigned")
    y = val.labels[val.index].numpy()
    ends = val.index.numpy() + T - 1
    stock = np.full(len(ends), -1)
    for s, seg in enumerate(info["segments"]["val"]):
        stock[(ends >= seg["offset"]) & (ends < seg["offset"] + seg["n_rows"])] = s
    _, d0, d1 = window_features(val, info["mu"], info["sd"])
    pers = np.where(d0 > 0, 0, np.where(d0 < 0, 2, 1))
    adj = json.load(open(os.path.join(RUNS, "logit_adjustment.json")))["models"]

    cache = os.path.join(OUT, "val_logits.npz")
    if os.path.exists(cache):
        npz = np.load(cache)
        Z = {t: npz[t] for t in MODELS}
        ep = {t: int(npz[t + "_epoch"]) for t in MODELS}
    else:
        Z, ep = {}, {}
        for t in MODELS:
            Z[t], ep[t] = logits(t, val)
            print(t, "logits done", flush=True)
        np.savez(cache, y=y, stock=stock, d0=d0, **Z, **{t + "_epoch": ep[t] for t in MODELS})

    pred = {}
    for t in MODELS:
        fb = adj[t]["val"]["free_bias"]
        pred[f"{t}_argmax"] = Z[t].argmax(1)
        pred[f"{t}_adjusted"] = (Z[t] + np.array([fb["b_up"], 0, fb["b_down"]])).argmax(1)
    pred["persistence"] = pers
    res = {"n_val": int(len(y)), "checkpoint_epochs": ep,
           "note": "adjusted = validation-tuned offsets from logit_adjustment.json (in-sample on validation)"}

    # 1. conditional on last observed price direction
    cond = {}
    for name, mask in (("last_up", d0 > 0), ("last_none", d0 == 0), ("last_down", d0 < 0)):
        cond[name] = {"n": int(mask.sum()), "label_mix": (np.bincount(y[mask], minlength=3) / mask.sum()).round(3).tolist(),
                      "predictors": {k: {kk: metrics(y[mask], p[mask])[kk] for kk in ("accuracy", "macro_f1", "mcc", "pred_share_stat")}
                                     | {"pred_mix": (np.bincount(p[mask], minlength=3) / mask.sum()).round(3).tolist()}
                                     for k, p in pred.items()}}
    res["conditional_on_last_move"] = cond

    # 2. persistence right vs wrong
    pr = {}
    pc = pers == y
    for k, p in pred.items():
        if k == "persistence":
            continue
        mc = p == y
        pr[k] = {"model_acc_when_persistence_right": float(mc[pc].mean()),
                 "model_acc_when_persistence_wrong": float(mc[~pc].mean()),
                 "both_right": int((mc & pc).sum()), "only_model_right": int((mc & ~pc).sum()),
                 "only_persistence_right": int((~mc & pc).sum()), "both_wrong": int((~mc & ~pc).sum()),
                 "agreement_with_persistence": float(np.mean(p == pers)),
                 "on_moves_(true_up_or_down)_only_model_right": int((mc & ~pc & (y != 1)).sum()),
                 "on_moves_only_persistence_right": int((~mc & pc & (y != 1)).sum())}
    res["persistence_right_vs_wrong"] = {"persistence_accuracy": float(pc.mean()), "by_model": pr}

    # 3. complementarity: cross-fitted stacking across validation stocks
    oh = np.eye(3)[pers]
    feats = {"persistence_only": np.column_stack([oh, d0, d1]),
             "mingru_only": Z["mingru_no_mlp"], "minlstm_only": Z["minlstm_no_mlp"],
             "mingru+persistence": np.column_stack([Z["mingru_no_mlp"], oh, d0, d1]),
             "minlstm+persistence": np.column_stack([Z["minlstm_no_mlp"], oh, d0, d1]),
             "mingru+minlstm": np.column_stack([Z["mingru_no_mlp"], Z["minlstm_no_mlp"]]),
             "all": np.column_stack([Z["mingru_no_mlp"], Z["minlstm_no_mlp"], oh, d0, d1])}
    folds = [(np.isin(stock, [0, 1, 2]), np.isin(stock, [3, 4])), (np.isin(stock, [3, 4]), np.isin(stock, [0, 1, 2]))]
    stack = {}
    for k, F in feats.items():
        p_out = np.zeros(len(y), int)
        for fit, ev in folds:
            m_, s_ = F[fit].mean(0), F[fit].std(0) + 1e-9
            clf = LogisticRegression(max_iter=1000, class_weight="balanced").fit((F[fit] - m_) / s_, y[fit])
            p_out[ev] = clf.predict((F[ev] - m_) / s_)
        mm = metrics(y, p_out)
        stack[k] = {kk: mm[kk] for kk in ("accuracy", "macro_f1", "mcc", "f1_up", "f1_down", "up_to_down", "down_to_up")}
    res["stacking_cross_fitted_over_val_stocks"] = stack

    # 4. directional precision-recall
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    pr_auc = {}
    for ci, (cname, ax) in enumerate(zip(("up", "down"), axes)):
        c = 0 if cname == "up" else 2
        yt = (y == c).astype(int)
        for t, col in zip(MODELS, ("#1f77b4", "#ff7f0e")):
            s = softmax(Z[t])[:, c]
            prec, rec, _ = precision_recall_curve(yt, s)
            ap = average_precision_score(yt, s)
            pr_auc[f"{t}_{cname}_AP"] = float(ap)
            ax.plot(rec, prec, color=col, label=f"{t} (AP {ap:.3f})")
        pp = pers == c
        ax.scatter([np.mean(pp[yt == 1])], [np.mean(yt[pp])], color="k", zorder=5, label="persistence")
        ax.axhline(yt.mean(), color="grey", ls=":", label=f"base rate {yt.mean():.3f}")
        pr_auc[f"base_rate_{cname}"] = float(yt.mean())
        pr_auc[f"persistence_{cname}_precision_recall"] = [float(np.mean(yt[pp])), float(np.mean(pp[yt == 1]))]
        ax.set_title(f"{cname} vs rest, validation day 7")
        ax.set_xlabel("recall")
        ax.set_ylabel("precision")
        ax.legend(fontsize=8)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "pr_curves.png"), dpi=150)
    res["directional_pr"] = pr_auc

    # 5. sign confusion and 6. per-stock
    res["sign_confusion"] = {k: {kk: metrics(y, p)[kk] for kk in ("up_correct", "up_to_down", "down_correct", "down_to_up", "confusion")}
                             for k, p in pred.items()}
    per = {}
    for s in range(5):
        m = stock == s
        per[f"stock_{s}"] = {"n": int(m.sum()), "label_mix": (np.bincount(y[m], minlength=3) / m.sum()).round(3).tolist(),
                             **{k: {"macro_f1": round(float(f1_score(y[m], p[m], average="macro")), 4),
                                    "mcc": round(metrics(y[m], p[m])["mcc"], 4)} for k, p in pred.items()}}
    res["per_stock"] = per
    with open(os.path.join(OUT, "predictions_analysis.json"), "w") as f:
        json.dump(res, f, indent=1)

    # markdown
    L = [f"# Prediction analysis, validation day 7 ({len(y):,} windows), realigned labels, h = 10", ""]
    L += ["## Conditional on last observed move (row t-1 → t)", "", "| condition | n | label mix u/s/d | " +
          " | ".join(f"{k} F1/MCC" for k in pred) + " |", "|" + "---|" * (3 + len(pred))]
    for c_, v in cond.items():
        L.append(f"| {c_} | {v['n']} | {v['label_mix']} | " + " | ".join(
            f"{v['predictors'][k]['macro_f1']:.3f}/{v['predictors'][k]['mcc']:.3f}" for k in pred) + " |")
    L += ["", "## Persistence right vs wrong", "", f"Persistence accuracy {res['persistence_right_vs_wrong']['persistence_accuracy']:.3f}", "",
          "| model | acc when pers. right | acc when pers. wrong | only model right | only pers. right | on moves: only model / only pers. |",
          "|---|---|---|---|---|---|"]
    for k, v in pr.items():
        L.append(f"| {k} | {v['model_acc_when_persistence_right']:.3f} | {v['model_acc_when_persistence_wrong']:.3f} | "
                 f"{v['only_model_right']} | {v['only_persistence_right']} | {v['on_moves_(true_up_or_down)_only_model_right']} / "
                 f"{v['on_moves_only_persistence_right']} |")
    L += ["", "## Complementarity: balanced LR stacking, cross-fitted over validation stocks", "",
          "| inputs | macro-F1 | MCC | F1 up | F1 down | U→D | D→U |", "|---|---|---|---|---|---|---|"]
    for k, v in stack.items():
        L.append(f"| {k} | {v['macro_f1']:.4f} | {v['mcc']:.4f} | {v['f1_up']:.3f} | {v['f1_down']:.3f} | {v['up_to_down']} | {v['down_to_up']} |")
    L += ["", "## Directional precision-recall (see pr_curves.png)", "", json.dumps(pr_auc, indent=1), "",
          "## Sign confusion", "", "| predictor | up correct | up→down | down correct | down→up |", "|---|---|---|---|---|"]
    for k, v in res["sign_confusion"].items():
        L.append(f"| {k} | {v['up_correct']} | {v['up_to_down']} | {v['down_correct']} | {v['down_to_up']} |")
    L += ["", "## Per stock (validation day 7; stock = order index)", "", "| stock | n | " +
          " | ".join(f"{k} F1/MCC" for k in pred) + " |", "|" + "---|" * (2 + len(pred))]
    for s_, v in per.items():
        L.append(f"| {s_} | {v['n']} | " + " | ".join(f"{v[k]['macro_f1']:.3f}/{v[k]['mcc']:.3f}" for k in pred) + " |")
    with open(os.path.join(OUT, "predictions_analysis.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
