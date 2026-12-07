"""
Shipped (paper) labels vs strict forward labels: same split (train days 1-6, val day 7, test days 8-10), same
eligible-window construction, same models and training recipe. Validation and TEST are both reported here
(test once per final model, at the user's request for a like-for-like comparison with the paper).

Decision rules: argmax, and per-class offsets fitted on the FULL validation day (grid as in Task 3B) then
applied unchanged to test. Metrics: accuracy, macro-F1, weighted-F1 (the paper's convention), MCC.

    .venv/bin/python scripts/deeplob/label_comparison.py
Writes results/label_comparison/label_comparison.json and .md
"""
import json
import os
import sys
import warnings

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
for p in ("scripts/diagnostics", "scripts/corrected", "scripts/features"):
    sys.path.insert(0, os.path.join(ROOT, p))
from cheap_classifiers import history_features  # noqa: E402
from fair_baselines import best_offsets, full_metrics, log_softmax  # noqa: E402
from logit_adjust import logits_of  # noqa: E402
from minrnn.protocols import load_day_segments, load_fi2010_protocol  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

OUT = os.path.join(ROOT, "results", "label_comparison")
T = 100
warnings.filterwarnings("ignore")
torch.set_num_threads(6)
RUNS = {
    "shipped": {"minGRU (no MLP) F3": "results/shipped_labels_k10_s0/mingru_F3_shipped.pt",
                "minGRU (no MLP) F0": "results/shipped_labels_k10_s0/mingru_F0_shipped.pt",
                "DeepLOB F0": "results/shipped_labels_k10_s0/deeplob_F0_shipped.pt"},
    "forward": {"minGRU (no MLP) F3": "results/features_neural_k10_s0/mingru_F3_T100.pt",
                "minGRU (no MLP) F0": "results/features_neural_k10_s0/mingru_F0_T100.pt",
                "DeepLOB F0": "results/features_neural_k10_s0/deeplob_F0.pt"},
}


def weighted_f1(m):
    cm = np.array(m["confusion_rows_true_cols_pred"], float)
    w = cm.sum(1) / cm.sum()
    return float(sum(w[i] * m["per_class"][c]["f1"] for i, c in enumerate(("up", "stationary", "down"))))


def score(y, p):
    m = full_metrics(y, p)
    return {"accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "weighted_f1": weighted_f1(m), "mcc": m["mcc"],
            "f1_per_class": {c: v["f1"] for c, v in m["per_class"].items()},
            "pred_share": m["prediction_frequency"], "confusion": m["confusion_rows_true_cols_pred"]}


def evaluate(lp_v, yv, lp_t, yt):
    _, bu, bd = best_offsets(lp_v, yv)
    b = np.array([bu, 0.0, bd])
    return {"offsets_fit_on_val": [bu, bd],
            "val_argmax": score(yv, lp_v.argmax(1)), "val_offsets": score(yv, (lp_v + b).argmax(1)),
            "test_argmax": score(yt, lp_t.argmax(1)), "test_offsets": score(yt, (lp_t + b).argmax(1)),
            "val_nll": float(-lp_v[np.arange(len(yv)), yv].mean()), "test_nll": float(-lp_t[np.arange(len(yt)), yt].mean())}


def main():
    os.makedirs(OUT, exist_ok=True)
    segs = load_day_segments(os.path.join(ROOT, "data_official", "day_segments.json"))
    res = {}
    for labels, runs in RUNS.items():
        res[labels] = {}
        cache = {}
        for name, path in runs.items():
            ck = torch.load(os.path.join(ROOT, path), map_location="cpu", weights_only=False)
            fs = ck["config"]["feature_set"]
            if fs not in cache:
                cache[fs] = load_fi2010_protocol(os.path.join(ROOT, "data", "fi2010"), 10, T, "days6_7_8-10",
                                                 purge="conservative", day_segments=segs, label_alignment=labels,
                                                 feature_set=fs)
            trn, val, tst, info = cache[fs]
            zv, yv = logits_of(ck, val)
            zt, yt = logits_of(ck, tst)
            r = evaluate(log_softmax(zv), yv, log_softmax(zt), yt)
            r.update({"checkpoint": path, "epoch": int(ck["epoch"])})
            res[labels][name] = r
            print(labels, name, "val acc %.4f mF1 %.4f | test acc %.4f mF1 %.4f wF1 %.4f MCC %.4f (offsets)" % (
                r["val_offsets"]["accuracy"], r["val_offsets"]["macro_f1"], r["test_offsets"]["accuracy"],
                r["test_offsets"]["macro_f1"], r["test_offsets"]["weighted_f1"], r["test_offsets"]["mcc"]), flush=True)
        # GBT on F3 with 100-row summaries (cheap baseline, refit on training windows only)
        trn, val, tst, info = load_fi2010_protocol(os.path.join(ROOT, "data", "fi2010"), 10, T, "days6_7_8-10",
                                                   purge="conservative", day_segments=segs, label_alignment=labels,
                                                   feature_set="f3")
        sel = np.random.default_rng(0).choice(len(trn.index), min(100_000, len(trn.index)), replace=False)
        etr = trn.index.numpy()[sel] + T - 1
        g = HistGradientBoostingClassifier(max_iter=200, max_depth=4, learning_rate=0.1, random_state=0)
        g.fit(history_features(trn.X.numpy(), etr, "H100"), trn.labels[trn.index[sel]].numpy())
        lpv = np.log(np.clip(g.predict_proba(history_features(val.X.numpy(), val.index.numpy() + T - 1, "H100")), 1e-12, 1))
        lpt = np.log(np.clip(g.predict_proba(history_features(tst.X.numpy(), tst.index.numpy() + T - 1, "H100")), 1e-12, 1))
        r = evaluate(lpv, val.labels[val.index].numpy(), lpt, tst.labels[tst.index].numpy())
        r.update({"checkpoint": "GBT refit (200 trees, depth 4, F3 100-row summaries)"})
        res[labels]["GBT F3 (H100)"] = r
        print(labels, "GBT F3", "test acc %.4f mF1 %.4f MCC %.4f" % (r["test_offsets"]["accuracy"],
                                                                     r["test_offsets"]["macro_f1"], r["test_offsets"]["mcc"]), flush=True)
    with open(os.path.join(OUT, "label_comparison.json"), "w") as f:
        json.dump(res, f, indent=1)

    L = ["# Shipped (paper) labels vs strict forward labels — same split, models and recipe", "",
         "Train days 1–6, validation day 7, test days 8–10; windows inside exact stock-day segments; horizon 10;",
         "offsets fitted on validation, applied unchanged to test. Weighted-F1 is the paper's convention.", "",
         "| Labels | Model | Val acc | Val macro-F1 | **Test acc** | **Test macro-F1** | Test weighted-F1 | **Test MCC** | Test argmax acc / macro-F1 |",
         "|---|---|---|---|---|---|---|---|---|"]
    for labels, rr in res.items():
        for name, r in rr.items():
            v, t, ta = r["val_offsets"], r["test_offsets"], r["test_argmax"]
            L.append(f"| {labels} | {name} | {v['accuracy']:.3f} | {v['macro_f1']:.3f} | {t['accuracy']:.3f} | "
                     f"{t['macro_f1']:.3f} | {t['weighted_f1']:.3f} | {t['mcc']:.3f} | {ta['accuracy']:.3f} / {ta['macro_f1']:.3f} |")
    with open(os.path.join(OUT, "label_comparison.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
