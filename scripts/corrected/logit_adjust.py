"""
Post-training decision-boundary optimisation (no retraining) for the corrected k=10 seed-0 checkpoints.

    y_hat = argmax_c (z_c + b_c)

Methods (all offsets chosen on VALIDATION only):
  A. Post-hoc logit adjustment, Menon et al., ICLR 2021 (arXiv:2007.07314):  b_c = -tau * log(pi_c),
     pi = training class prior. tau = 1 is their balanced-error-optimal choice; tau is also tuned on validation.
  B. Free per-class offsets (threshold moving, cf. Lipton, Elkan & Narayanaswamy 2014, arXiv:1402.1892, who
     show the F1-optimal decision threshold generally differs from the argmax/0.5 rule): b_stat = 0,
     (b_up, b_down) grid-searched to maximise validation macro-F1.
Robustness: 2-fold cross-fitting across validation stocks (fit on some stocks of day 7, score on the others).
Test logits are computed once; the test set is scored only for the final, validation-chosen settings.

    .venv/bin/python scripts/corrected/logit_adjust.py
Writes results/_archive_historical/corrected_k10_s0/logit_adjustment.json and .md
"""
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))
from minrnn.models import build_model, set_inference_mode  # noqa: E402
from minrnn.protocols import load_day_segments, load_fi2010_protocol  # noqa: E402
from val_baselines import raw_windows_features, report  # noqa: E402

OUT = os.path.join(ROOT, "results", "_archive_historical", "corrected_k10_s0")
H, T = 10, 100
torch.set_num_threads(6)
GRID = np.round(np.arange(-1.0, 3.0001, 0.05), 3)
TAUS = np.round(np.arange(0.0, 3.0001, 0.05), 3)


def logits_of(ck, split):
    c = ck["config"]
    m = build_model(c["model"], n_features=c["n_features"], d_model=c["d_model"], n_layers=c["n_layers"],
                    expansion=c["expansion"], dropout=c["dropout"], use_conv=c["use_conv"], use_mlp=c["use_mlp"],
                    use_last_rows=c.get("use_last_rows"), mlp_rows=c.get("mlp_rows", 1),
                    mlp_hidden=c.get("mlp_hidden", 128))
    m.load_state_dict(ck["model_state"])
    set_inference_mode(m, "parallel")
    m.eval()
    zs, ys = [], []
    with torch.no_grad():
        for xb, yb in split.batches(1024, False, "cpu"):
            zs.append(m(xb))
            ys.append(yb)
    return torch.cat(zs).numpy().astype(np.float64), torch.cat(ys).numpy()


def macro_f1_fast(y, p):
    f = []
    for c in range(3):
        tp = np.sum((p == c) & (y == c))
        fp = np.sum((p == c) & (y != c))
        fn = np.sum((p != c) & (y == c))
        f.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return float(np.mean(f))


def best_free_bias(z, y):
    best = (-1, 0.0, 0.0)
    for bu in GRID:
        zu = z[:, 0] + bu
        for bd in GRID:
            p = np.argmax(np.stack([zu, z[:, 1], z[:, 2] + bd], 1), 1)
            f = macro_f1_fast(y, p)
            if f > best[0]:
                best = (f, float(bu), float(bd))
    return best


def best_tau(z, y, logpi):
    best = (-1, 0.0)
    for t in TAUS:
        f = macro_f1_fast(y, np.argmax(z - t * logpi, 1))
        if f > best[0]:
            best = (f, float(t))
    return best


def apply(z, b):
    return np.argmax(z + np.asarray(b)[None, :], 1)


def main():
    segs = load_day_segments(os.path.join(ROOT, "data_official", "day_segments.json"))
    trn, val, tst, info = load_fi2010_protocol(os.path.join(ROOT, "data", "fi2010"), H, T, "days6_7_8-10",
                                               purge="conservative", day_segments=segs,
                                               label_alignment="realigned")
    ytr = trn.labels[trn.index].numpy()
    pi = np.bincount(ytr, minlength=3) / len(ytr)
    logpi = np.log(pi)
    # validation stock id of every validation window (for cross-fitting)
    ends = val.index.numpy() + T - 1
    stock = np.full(len(ends), -1)
    for s, seg in enumerate(info["segments"]["val"]):
        stock[(ends >= seg["offset"]) & (ends < seg["offset"] + seg["n_rows"])] = s
    folds = [(np.isin(stock, [0, 1, 2]), np.isin(stock, [3, 4])), (np.isin(stock, [3, 4]), np.isin(stock, [0, 1, 2]))]

    res = {"references": {
        "logit_adjustment": "Menon, Jayasumana, Rawat, Jain, Veit, Kumar. Long-tail learning via logit adjustment. "
                            "ICLR 2021. arXiv:2007.07314",
        "threshold_moving_F1": "Lipton, Elkan, Narayanaswamy. Thresholding Classifiers to Maximize F1 Score. "
                               "ECML-PKDD 2014. arXiv:1402.1892"},
        "train_prior": dict(zip(["up", "stationary", "down"], pi.round(4).tolist())),
        "selection_metric": "validation macro-F1", "models": {}}

    # persistence reference (no learning)
    musd = (info["mu"], info["sd"])
    _, last_va, _ = raw_windows_features(val, *musd)
    _, last_te, _ = raw_windows_features(tst, *musd)
    pers = lambda last: np.where(last > 0, 0, np.where(last < 0, 2, 1))  # noqa: E731
    yva_all = val.labels[val.index].numpy()
    yte_all = tst.labels[tst.index].numpy()
    res["persistence"] = {"val": report(yva_all, pers(last_va)), "test": report(yte_all, pers(last_te))}

    for tag in ("minlstm_no_mlp", "mingru_no_mlp"):
        ck = torch.load(os.path.join(OUT, f"{tag}.pt"), map_location="cpu", weights_only=False)
        zv, yv = logits_of(ck, val)
        print(tag, "val logits", zv.shape, flush=True)
        r = {"checkpoint_epoch": int(ck["epoch"]), "val": {}, "test": {}, "cross_fit_val": {}}
        r["val"]["argmax"] = report(yv, apply(zv, [0, 0, 0]))
        r["val"]["menon_tau1"] = report(yv, apply(zv, -logpi))
        ft, tau = best_tau(zv, yv, logpi)
        r["val"]["menon_tau_tuned"] = dict(report(yv, apply(zv, -tau * logpi)), tau=tau)
        fb, bu, bd = best_free_bias(zv, yv)
        r["val"]["free_bias"] = dict(report(yv, apply(zv, [bu, 0, bd])), b_up=bu, b_down=bd)
        # cross-fitting across validation stocks
        cf = {"menon_tau_tuned": [], "free_bias": []}
        for fit, ev in folds:
            _, t_ = best_tau(zv[fit], yv[fit], logpi)
            cf["menon_tau_tuned"].append({"tau": t_, "heldout_macro_f1": macro_f1_fast(yv[ev], apply(zv[ev], -t_ * logpi)),
                                          "heldout_argmax_macro_f1": macro_f1_fast(yv[ev], apply(zv[ev], [0, 0, 0]))})
            _, bu_, bd_ = best_free_bias(zv[fit], yv[fit])
            cf["free_bias"].append({"b_up": bu_, "b_down": bd_,
                                    "heldout_macro_f1": macro_f1_fast(yv[ev], apply(zv[ev], [bu_, 0, bd_])),
                                    "heldout_argmax_macro_f1": macro_f1_fast(yv[ev], apply(zv[ev], [0, 0, 0]))})
        r["cross_fit_val"] = cf
        # test: one forward pass, scored only for the validation-chosen settings
        zt, yt = logits_of(ck, tst)
        r["test"]["argmax"] = report(yt, apply(zt, [0, 0, 0]))
        r["test"]["menon_tau1"] = report(yt, apply(zt, -logpi))
        r["test"]["menon_tau_tuned"] = dict(report(yt, apply(zt, -tau * logpi)), tau=tau)
        r["test"]["free_bias"] = dict(report(yt, apply(zt, [bu, 0, bd])), b_up=bu, b_down=bd)
        res["models"][tag] = r
        print(tag, {k: round(v["macro_f1"], 4) for k, v in r["val"].items()},
              {k: round(v["macro_f1"], 4) for k, v in r["test"].items()}, flush=True)

    with open(os.path.join(OUT, "logit_adjustment.json"), "w") as f:
        json.dump(res, f, indent=1)

    md = ["# Post-training decision-boundary optimisation (corrected protocol, k = 10, seed 0)", "",
          "Offsets chosen on validation (day 7) only; test (days 8-10) scored once per chosen setting.", "",
          f"Training prior (up/stat/down): {pi.round(4).tolist()}; Menon offset -log(pi) = {(-logpi).round(3).tolist()}", ""]
    hdr = "| Model / rule | b (up, stat, down) | Val macro-F1 | Val MCC | Test acc | Test macro-F1 | Test MCC | Test F1 up/stat/down | Test share stationary |"
    md += [hdr, "|" + "---|" * 9]
    for tag, r in res["models"].items():
        for k in ("argmax", "menon_tau1", "menon_tau_tuned", "free_bias"):
            v, t = r["val"][k], r["test"][k]
            if k == "argmax":
                b = "(0, 0, 0)"
            elif k == "free_bias":
                b = f"({v['b_up']:+.2f}, 0, {v['b_down']:+.2f})"
            else:
                tau = 1.0 if k == "menon_tau1" else v["tau"]
                b = "τ=%.2f → (%+.2f, %+.2f, %+.2f)" % (tau, *(-tau * logpi))
            pc = t["per_class"]
            md.append(f"| {tag} {k} | {b} | {v['macro_f1']:.4f} | {v['mcc']:.4f} | {t['accuracy']:.4f} | "
                      f"{t['macro_f1']:.4f} | {t['mcc']:.4f} | {pc['up']['f1']:.3f}/{pc['stationary']['f1']:.3f}/"
                      f"{pc['down']['f1']:.3f} | {t['pred_share']['stationary']:.3f} |")
    p = res["persistence"]
    md.append(f"| persistence (reference) | – | {p['val']['macro_f1']:.4f} | {p['val']['mcc']:.4f} | "
              f"{p['test']['accuracy']:.4f} | {p['test']['macro_f1']:.4f} | {p['test']['mcc']:.4f} | "
              f"{p['test']['per_class']['up']['f1']:.3f}/{p['test']['per_class']['stationary']['f1']:.3f}/"
              f"{p['test']['per_class']['down']['f1']:.3f} | {p['test']['pred_share']['stationary']:.3f} |")
    md += ["", "Cross-fitting on validation stocks (fit on 3 stocks / score on 2, and reverse):", ""]
    for tag, r in res["models"].items():
        for k, lst in r["cross_fit_val"].items():
            md.append(f"- {tag} {k}: held-out macro-F1 " + ", ".join(
                f"{x['heldout_macro_f1']:.4f} (argmax {x['heldout_argmax_macro_f1']:.4f})" for x in lst))
    for tag, r in res["models"].items():
        t = r["test"]["free_bias"]
        md += ["", f"## {tag}, free-bias rule, test per-class", "| class | precision | recall | F1 |", "|---|---|---|---|"]
        for c, v in t["per_class"].items():
            md.append(f"| {c} | {v['precision']:.4f} | {v['recall']:.4f} | {v['f1']:.4f} |")
        md.append("")
        md.append("Confusion (rows true up/stat/down, cols predicted): `" + str(t["confusion_rows_true_cols_pred"]) + "`")
    with open(os.path.join(OUT, "logit_adjustment.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
