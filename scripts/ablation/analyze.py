"""
Collect the ablation runs, derive the extra metrics, write the summary CSV / figures / config.

  .venv/bin/python scripts/ablation/analyze.py

Inputs : results/_archive_historical/main/minlstm_k10_s0.json (A0, historical, read-only)
         results/_archive_historical/ablation_k10_s0/A{1,2,3}_*.json (+ .log) written by train.py
Outputs: results/_archive_historical/ablation_k10_s0/A0_baseline.json   (copy of the historical JSON + derived fields)
         "ablation_extra" key added to A1..A3 JSONs  (all original train.py keys left unchanged)
         ablation_summary.csv, ablation_table.md, training_curves.png,
         accuracy_complexity_tradeoff.png, experiment_config.json
Per-class precision/recall/F1 and MCC are computed exactly from the stored 3x3 test confusion matrix
(rows = true class, cols = predicted; 0 = up, 1 = stationary, 2 = down).
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import csv
import glob
import hashlib
import json
import platform
import re

import numpy as np
import sklearn
import torch
from sklearn.metrics import matthews_corrcoef, precision_recall_fscore_support

from macs import count_macs
from minrnn.models import build_model, count_params

OUT = "results/_archive_historical/ablation_k10_s0"
RUNS = [  # id, label, json, use_conv, use_mlp
    ("A0_baseline", "A0 Full minLSTM", "results/_archive_historical/main/minlstm_k10_s0.json", True, True),
    ("A1_no_mlp", "A1 No MLP", f"{OUT}/A1_no_mlp.json", True, False),
    ("A2_no_conv", "A2 No Conv4", f"{OUT}/A2_no_conv.json", False, True),
    ("A3_no_mlp_no_conv", "A3 No MLP, no Conv4", f"{OUT}/A3_no_mlp_no_conv.json", False, False),
]
CLASSES = ["up", "stationary", "down"]


def from_confusion(cm):
    cm = np.asarray(cm)
    y, p = [], []
    for i in range(3):
        for j in range(3):
            y += [i] * int(cm[i, j]); p += [j] * int(cm[i, j])
    y, p = np.array(y), np.array(p)
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=[0, 1, 2], zero_division=0)
    return {"per_class": {c: {"precision": float(pr[k]), "recall": float(rc[k]), "f1": float(f1[k]),
                              "support": int(sup[k])} for k, c in enumerate(CLASSES)},
            "mcc": float(matthews_corrcoef(y, p))}


def device_from_log(path):
    if not os.path.exists(path):
        return None, None
    s = open(path).read()
    m = re.search(r"device=(\w+)", s)
    return (m.group(1) if m else None), len(re.findall(r"fall ?back", s, re.I))


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    rows, data = [], {}
    for vid, label, path, uc, um in RUNS:
        if not os.path.exists(path):
            print(f"missing {path} - skipped"); continue
        d = json.load(open(path))
        torch.manual_seed(0)
        model = build_model("minlstm", n_features=40, d_model=64, n_layers=2, expansion=2, dropout=0.1,
                            use_conv=uc, use_mlp=um)
        n = count_params(model)
        assert n == d["params"], (vid, n, d["params"])
        mc = count_macs(model)
        hist = d["history"]
        vf = [h["val_f1"] for h in hist]
        best_ep = hist[int(np.argmax(vf))]["epoch"]
        dev, nfb = device_from_log(f"{OUT}/{vid}.log")
        if vid == "A0_baseline":
            dev, nfb = d["args"]["device"], None
        extra = {**from_confusion(d["test"]["confusion"]),
                 "use_conv": uc, "use_mlp": um, "params": n,
                 "macs_per_window": mc["total"], "macs_streaming_per_event": mc["streaming_per_event"],
                 "macs_last_step_pruned_window": mc["last_step_pruned"], "macs_by_group": mc["by_group"],
                 "storage_bytes": {"fp32": 4 * n, "int16": 2 * n, "int8": n},
                 "best_epoch": best_ep, "epochs_completed": len(hist),
                 "early_stopped": len(hist) < d["args"]["epochs"],
                 "train_sec": d["train_sec"], "device": dev, "mps_fallback_mentions_in_log": nfb}
        data[vid] = (label, d, extra)
        if vid == "A0_baseline":
            json.dump({**d, "ablation_extra": extra,
                       "ablation_note": "Copy of results/_archive_historical/main/minlstm_k10_s0.json (historical run, not retrained) "
                                        "with derived metrics added under ablation_extra."},
                      open(f"{OUT}/A0_baseline.json", "w"), indent=1)
        else:
            d["ablation_extra"] = extra
            json.dump(d, open(path, "w"), indent=1)

    a0 = data["A0_baseline"]
    p0, m0, f0 = a0[2]["params"], a0[2]["macs_per_window"], a0[1]["test"]["f1"]
    v0 = a0[1]["best_val_f1"]
    hdr = ["id", "architecture", "conv4", "mlp", "params", "param_reduction_pct", "macs_per_window",
           "mac_reduction_pct", "macs_streaming_per_event", "val_f1_best", "delta_val_f1_pp", "test_f1",
           "delta_test_f1_pp", "test_acc", "test_precision", "test_recall", "mcc",
           "f1_up", "f1_stationary", "f1_down", "best_epoch", "epochs_completed", "train_sec", "device",
           "fp32_bytes", "int16_bytes", "int8_bytes"]
    for vid, (label, d, e) in data.items():
        t = d["test"]
        rows.append([vid, label, e["use_conv"], e["use_mlp"], e["params"],
                     round(100 * (1 - e["params"] / p0), 2), e["macs_per_window"],
                     round(100 * (1 - e["macs_per_window"] / m0), 2), e["macs_streaming_per_event"],
                     round(100 * d["best_val_f1"], 2), round(100 * (d["best_val_f1"] - v0), 2),
                     round(100 * t["f1"], 2), round(100 * (t["f1"] - f0), 2), round(100 * t["accuracy"], 2),
                     round(100 * t["precision"], 2), round(100 * t["recall"], 2), round(e["mcc"], 4),
                     *[round(100 * e["per_class"][c]["f1"], 2) for c in CLASSES],
                     e["best_epoch"], e["epochs_completed"], round(e["train_sec"]), e["device"],
                     *e["storage_bytes"].values()])
    with open(f"{OUT}/ablation_summary.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(hdr); w.writerows(rows)

    # markdown table
    md = ["| Architecture | Parameters | Parameter reduction | MACs/window | MAC reduction | Validation F1 | "
          "Test F1 | Δ Test F1 (pp) | Accuracy | MCC | Training time |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        tm = f"{r[22] // 60}m {r[22] % 60:02d}s" + (" †" if r[0] == "A0_baseline" else "")
        md.append(f"| {r[1]} | {r[4]:,} | {r[5]:.2f}% | {r[6]:,} | {r[7]:.2f}% | {r[9]:.2f}% | {r[11]:.2f}% | "
                  f"{r[12]:+.2f} | {r[13]:.2f}% | {r[16]:.4f} | {tm} |")
    open(f"{OUT}/ablation_table.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))

    # figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ids = list(data)
    labels = [data[i][0].replace(" ", "\n", 1) for i in ids]
    col = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"][:len(ids)]

    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    for k, vid in enumerate(ids):
        h = data[vid][1]["history"]; ep = [x["epoch"] for x in h]
        axs[0].plot(ep, [x["train_loss"] for x in h], "-o", ms=3, c=col[k], label=data[vid][0])
        axs[1].plot(ep, [x["val_loss"] for x in h], "-o", ms=3, c=col[k], label=data[vid][0])
        axs[2].plot(ep, [100 * x["val_f1"] for x in h], "-o", ms=3, c=col[k], label=data[vid][0])
        be = data[vid][2]["best_epoch"]
        axs[2].plot(be, 100 * data[vid][1]["best_val_f1"], "*", ms=14, c=col[k], mec="k")
    for ax, t in zip(axs, ["Training loss", "Validation loss", "Validation macro-F1 (%)  (★ = selected checkpoint)"]):
        ax.set_title(t); ax.set_xlabel("Epoch"); ax.grid(alpha=.3)
    axs[0].legend(fontsize=8)
    fig.suptitle("minLSTM Conv4/MLP ablation, FI-2010 k=10, seed 0 (single seed, preliminary)")
    fig.tight_layout(); fig.savefig(f"{OUT}/training_curves.png", dpi=140); plt.close(fig)

    fig, axs = plt.subplots(2, 2, figsize=(12, 9))
    x = np.arange(len(ids)); wdt = .38
    vals = [100 * data[i][1]["best_val_f1"] for i in ids]; tests = [100 * data[i][1]["test"]["f1"] for i in ids]
    b1 = axs[0, 0].bar(x - wdt / 2, vals, wdt, label="Validation (selection)", color="#8172B3")
    b2 = axs[0, 0].bar(x + wdt / 2, tests, wdt, label="Test (reported only)", color="#64B5CD")
    axs[0, 0].bar_label(b1, fmt="%.2f", fontsize=8); axs[0, 0].bar_label(b2, fmt="%.2f", fontsize=8)
    axs[0, 0].set_ylim(min(vals + tests) - 5, max(vals + tests) + 3)
    axs[0, 0].set_title("Macro-F1 (%)"); axs[0, 0].legend(fontsize=8)
    pr = [data[i][2]["params"] for i in ids]
    bb = axs[0, 1].bar(x, pr, color=col); axs[0, 1].bar_label(bb, labels=[f"{p:,}" for p in pr], fontsize=8)
    axs[0, 1].set_title("Trainable parameters")
    mm = [data[i][2]["macs_per_window"] / 1e6 for i in ids]
    bb = axs[1, 0].bar(x, mm, color=col); axs[1, 0].bar_label(bb, fmt="%.2f M", fontsize=8)
    axs[1, 0].set_title("Linear + Conv MACs per 100-event window (millions)")
    for ax in (axs[0, 0], axs[0, 1], axs[1, 0]):
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9); ax.grid(axis="y", alpha=.3)
    for k, vid in enumerate(ids):
        axs[1, 1].scatter(mm[k], vals[k], s=120, c=col[k], edgecolor="k", zorder=3)
        axs[1, 1].annotate(data[vid][0], (mm[k], vals[k]), textcoords="offset points", xytext=(6, 6), fontsize=9)
    axs[1, 1].set_xlabel("MACs per window (millions)"); axs[1, 1].set_ylabel("Best validation macro-F1 (%)")
    axs[1, 1].set_title("Validation macro-F1 vs compute"); axs[1, 1].grid(alpha=.3)
    fig.suptitle("Accuracy vs complexity, FI-2010 k=10, seed 0 (single seed, preliminary)")
    fig.tight_layout(); fig.savefig(f"{OUT}/accuracy_complexity_tradeoff.png", dpi=140); plt.close(fig)

    # experiment config / provenance
    src = sorted(["train.py", "run_all.py", "bench_runtime.py", "make_tables.py", "make_figures.py"]
                 + glob.glob("minrnn/*.py") + glob.glob("scripts/ablation/*"))
    cfg = {"purpose": "minLSTM Conv4/MLP architecture ablation, preliminary (single seed)",
           "dataset": {"name": "FI-2010", "variant": "NoAuction / DecPre (decimal-precision normalised files as shipped), "
                                                     "then z-scored per feature on the train split by minrnn.features.fit_norm",
                       "train_file": "data/fi2010/Train_Dst_NoAuction_DecPre_CF_7.npy (first 80% train, last 20% val, chronological)",
                       "test_files": ["data/fi2010/Test_Dst_NoAuction_DecPre_CF_7.npy", "..._CF_8.npy", "..._CF_9.npy"],
                       "horizon_k": 10, "label_row": 40, "label_threshold": 0.002, "window": 100, "features": 40,
                       "file_sha256": {f: sha(f) for f in sorted(glob.glob("data/fi2010/*.npy"))}},
           "hyperparameters": {k: a0[1]["args"][k] for k in
                               ["d_model", "layers", "expansion", "dropout", "forget_bias", "window", "epochs",
                                "batch_size", "lr", "weight_decay", "clip", "patience", "seed", "eval_mode"]},
           "fixed_by_code": {"mlp_hidden": 256, "conv_kernel": 4, "recurrent_hidden": 128, "optimizer": "AdamW",
                             "schedule": "linear warm-up 10% of total steps, then cosine to 0 over epochs*steps",
                             "loss": "unweighted cross-entropy (no class weighting in this codebase)",
                             "selection": "checkpoint with best validation macro-F1; early stop after 5 epochs w/o improvement"},
           "variants": {vid: {"use_conv": e["use_conv"], "use_mlp": e["use_mlp"],
                              "flags": " ".join(f for f, on in (("--no-conv", not e["use_conv"]), ("--no-mlp", not e["use_mlp"])) if on)}
                        for vid, (_, _, e) in data.items()},
           "software": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
                        "sklearn": sklearn.__version__, "platform": platform.platform(),
                        "mps_available": torch.backends.mps.is_available()},
           "source_sha256": {f: sha(f) for f in src if os.path.isfile(f)},
           "source_modifications": "None to existing files. Added scripts/ablation/{verify.py,macs.py,run_ablation.sh,"
                                   "bench_latency.py,analyze.py}. analyze.py adds an 'ablation_extra' key to the A1-A3 "
                                   "JSONs written by train.py.",
           "a0_note": "A0 not retrained: historical results/_archive_historical/main/minlstm_k10_s0.* (historical run, same code and "
                      "hyperparameters); its checkpoint was re-evaluated and reproduces the stored metrics exactly."}
    json.dump(cfg, open(f"{OUT}/experiment_config.json", "w"), indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
