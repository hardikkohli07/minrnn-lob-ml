"""
Aggregate results/*.json into paper-style tables (markdown), mean +/- std over seeds.

  python make_tables.py                                  # -> results/RESULTS.md
  python make_tables.py --main-dir results_pilot --out results_pilot/RESULTS.md
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

GROUPS = [("Traditional RNNs", ["gru", "lstm"]),
          ("Transformers", ["transformer"]),
          ("CNN-LSTM (LOB-specific)", ["deeplob"]),
          ("Minimal RNNs", ["mingru", "minlstm"])]
NAMES = {"gru": "GRU", "lstm": "LSTM", "transformer": "Transformer", "deeplob": "DeepLOB",
         "mingru": "minGRU (Ours)", "minlstm": "minLSTM (Ours)"}
METRICS = [("accuracy", "Acc"), ("precision", "Prec"), ("recall", "Rec"), ("f1", "F1")]


def load(d):
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, "*.json")))]


def fmt(v, pct=True):
    if not v:
        return "–"
    v = np.array(v) * (100 if pct else 1)
    return f"{v.mean():.2f}" if len(v) == 1 else f"{v.mean():.2f} ± {v.std():.2f}"


def main_tables(runs):
    by = defaultdict(list)                               # (model, k) -> [run]
    for r in runs:
        by[(r["model"], r["horizon"])].append(r)
    ks = sorted({k for _, k in by})
    present = [m for _, ms in GROUPS for m in ms if any((m, k) in by for k in ks)]
    seeds = sorted({r["seed"] for r in runs})
    out = []

    for metric, label in [("f1", "macro-F1"), ("accuracy", "Accuracy")]:
        hdr = "| Group | Method | " + " | ".join(f"k = {k}" for k in ks) + " | Average |"
        out += [f"**Table {1 if metric == 'f1' else 2}: FI-2010 {label} (%) by prediction "
                f"horizon k** (higher is better; mean ± std over {len(seeds)} seed(s))", "",
                hdr, "|" + "---|" * (len(ks) + 3)]
        for g, ms in GROUPS:
            for m in ms:
                if m not in present:
                    continue
                cells, avg = [], []
                for k in ks:
                    vals = [r["test"][metric] for r in by.get((m, k), [])]
                    cells.append(fmt(vals))
                    if vals:
                        avg.append(np.mean(vals))
                full = len(avg) == len(ks)
                out.append(f"| {g} | {NAMES[m]} | " + " | ".join(cells) +
                           f" | {fmt([np.mean(avg)]) if full else '–'} |")
        out.append("")

    out += [f"**Table 3: Extended FI-2010 results (Accuracy / Precision / Recall / F1, macro, %)**", ""]
    out += ["| k | Method | Params | " + " | ".join(l for _, l in METRICS) + " |",
            "|---|---|---|" + "---|" * len(METRICS)]
    for k in ks:
        for _, ms in GROUPS:
            for m in ms:
                rs = by.get((m, k), [])
                if not rs:
                    continue
                out.append(f"| {k} | {NAMES[m]} | {rs[0]['params']:,} | " +
                           " | ".join(fmt([r["test"][mt] for r in rs]) for mt, _ in METRICS) + " |")
    out.append("")
    return out


def ablation_table(runs):
    if not runs:
        return []
    order = [("base", "minLSTM"), ("conv", "minLSTM (+ Conv)"), ("mlp", "minLSTM (+ MLP)"),
             ("conv_mlp", "minLSTM (+ Conv + MLP)")]
    by = defaultdict(list)
    for r in runs:
        by[r["tag"].split("_k")[0].replace("minlstm_", "")].append(r)
    k = runs[0]["horizon"]
    out = [f"**Table 4: Architecture ablation on FI-2010 (k = {k})** (mean ± std over seeds)", "",
           "| Model | Accuracy | F1 |", "|---|---|---|"]
    for key, name in order:
        rs = by.get(key, [])
        out.append(f"| {name} | {fmt([r['test']['accuracy'] for r in rs])} | "
                   f"{fmt([r['test']['f1'] for r in rs])} |")
    return out + [""]


def init_table(runs):
    if not runs:
        return []
    out = ["**Forget-gate bias initialisation (paper App. D.4)** – test F1 (%) and epoch at which "
           "the best validation F1 was reached", "", "| Layers | bias += 0 | bias += 3 |", "|---|---|---|"]
    by = {r["tag"]: r for r in runs}
    for L in (1, 2, 3):
        row = []
        for fb in (0, 3):
            r = next((v for t, v in by.items() if t.startswith(f"minlstm_L{L}_fb{fb}_")), None)
            if r is None:
                row.append("–")
                continue
            best_ep = max(r["history"], key=lambda h: h["val_f1"])["epoch"]
            row.append(f"{100*r['test']['f1']:.2f} (best @ ep {best_ep})")
        out.append(f"| {L} | " + " | ".join(row) + " |")
    return out + [""]


def capacity_table(runs):
    if not runs:
        return []
    out = ["**minLSTM capacity sweep** (single seed; sorted by validation macro-F1 - pick the model on "
           "validation, report test)", "",
           "| Layers | d_model | forget bias | Params | best val F1 | test acc | test F1 |", "|---|---|---|---|---|---|---|"]
    for r in sorted(runs, key=lambda r: -r["best_val_f1"]):
        a = r["args"]
        out.append(f"| {a['layers']} | {a['d_model']} | +{a['forget_bias']:g} | {r['params']:,} | "
                   f"{100*r['best_val_f1']:.2f} | {100*r['test']['accuracy']:.2f} | {100*r['test']['f1']:.2f} |")
    return out + [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capacity-dir", default="results/capacity")
    ap.add_argument("--main-dir", default="results/_archive_historical/main")
    ap.add_argument("--ablation-dir", default="results/ablation")
    ap.add_argument("--init-dir", default="results/init")
    ap.add_argument("--out", default="results/_archive_historical/RESULTS.md")
    a = ap.parse_args()
    lines = ["# minLSTM / minGRU on FI-2010", ""]
    lines += main_tables(load(a.main_dir))
    lines += ablation_table(load(a.ablation_dir))
    lines += init_table(load(a.init_dir))
    lines += capacity_table(load(a.capacity_dir))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    open(a.out, "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
