"""
Argmax vs cross-fitted decision offsets for every checkpoint in a run directory, VALIDATION ONLY.

    .venv/bin/python scripts/diagnostics/decision_rules.py --run-dir results/<dir>

Uses the same stock folds, offset grid and pooled held-out predictions as scripts/diagnostics/fair_baselines.py.
Also reports Menon post-hoc tau=1 and validation NLL. Rebuilds each run's exact protocol from its JSON args
(labels, purge, feature set, rolling-fold days).
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(ROOT, "scripts", "corrected"))
from fair_baselines import best_offsets, full_metrics, log_softmax  # noqa: E402
from logit_adjust import logits_of  # noqa: E402
from minrnn.protocols import load_day_segments, load_fi2010_protocol  # noqa: E402

T = 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    a = ap.parse_args()
    segs = load_day_segments(os.path.join(ROOT, "data_official", "day_segments.json"))
    out, cache = {}, {}
    for js in sorted(glob.glob(os.path.join(a.run_dir, "*.json"))):
        d = json.load(open(js))
        if "args" not in d:
            continue
        ar = d["args"]
        key = (ar["horizon"], ar["label_alignment"], ar["purge"], ar.get("features") or "raw")
        if key not in cache:
            trn, val, _t, info = load_fi2010_protocol(os.path.join(ROOT, "data", "fi2010"), ar["horizon"], T,
                                                      ar["protocol"], purge=ar["purge"], day_segments=segs,
                                                      label_alignment=ar["label_alignment"], feature_set=key[3])
            ytr = trn.labels[trn.index].numpy()
            ends = val.index.numpy() + T - 1
            stock = np.full(len(ends), -1)
            for s, seg in enumerate(info["segments"]["val"]):
                stock[(ends >= seg["offset"]) & (ends < seg["offset"] + seg["n_rows"])] = s
            cache[key] = (val, np.log(np.bincount(ytr, minlength=3) / len(ytr)), stock)
        val, logpi, stock = cache[key]
        ck = torch.load(d["checkpoint"], map_location="cpu", weights_only=False)
        z, y = logits_of(ck, val)
        lp = log_softmax(z)
        p_cf, offs = np.zeros(len(y), int), []
        for fit, ev in ((np.isin(stock, [0, 1, 2]), np.isin(stock, [3, 4])), (np.isin(stock, [3, 4]), np.isin(stock, [0, 1, 2]))):
            _, bu, bd = best_offsets(lp[fit], y[fit])
            offs.append((bu, bd))
            p_cf[ev] = np.argmax(lp[ev] + np.array([bu, 0, bd]), 1)
        r = {"loss": d.get("loss"), "features": key[3], "epoch": int(ck["epoch"]), "params": d.get("params"),
             "val_nll": float(-np.mean(lp[np.arange(len(y)), y])),
             "argmax": full_metrics(y, lp.argmax(1)), "menon_tau1": full_metrics(y, (lp - logpi).argmax(1)),
             "threshold_cross_fitted": full_metrics(y, p_cf), "offsets": offs}
        out[os.path.basename(js)] = r
        t = r["threshold_cross_fitted"]
        print(f"{os.path.basename(js)}: nll {r['val_nll']:.4f} argmax F1 {r['argmax']['macro_f1']:.4f} | "
              f"thr F1 {t['macro_f1']:.4f} MCC {t['mcc']:.4f} acc {t['accuracy']:.4f} offsets {offs}", flush=True)
    with open(os.path.join(a.run_dir, "decision_rules_val.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
