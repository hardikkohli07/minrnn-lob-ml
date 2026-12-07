"""
Run the full experiment suite (resumable: finished runs are skipped).

  python run_all.py main       # Table 1/2: all models x horizons x seeds
  python run_all.py ablation   # Table 3:   minLSTM +/- Conv, +/- MLP   (paper Table 6)
  python run_all.py init       # Figure:    forget-gate bias init, 1-3 layers (paper Fig. 5)
  python run_all.py capacity   # layers {2,3,4} x width {64,128} x forget-bias {0,3} for minLSTM (1 seed, k=50)
  python run_all.py all

Extra flags are forwarded to train.py, e.g.
  python run_all.py main --models minlstm mingru --seeds 0 --epochs 10 -- --device cpu
"""
import argparse
import os
import subprocess
import sys

MODELS = ["gru", "lstm", "transformer", "deeplob", "mingru", "minlstm"]
HORIZONS = [10, 20, 50, 100]


def run(tag, out_dir, extra, fwd):
    if os.path.exists(os.path.join(out_dir, f"{tag}.json")):
        print(f"skip {tag} (done)")
        return
    cmd = [sys.executable, "train.py", "--tag", tag, "--out-dir", out_dir] + extra + fwd
    print(">>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("suite", choices=["main", "ablation", "init", "capacity", "all"])
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--horizons", nargs="+", type=int, default=HORIZONS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--ablation-horizon", type=int, default=50)
    ap.add_argument("--init-horizon", type=int, default=50)
    ap.add_argument("--init-epochs", type=int, default=10)
    a, fwd = ap.parse_known_args()
    fwd = [x for x in fwd if x != "--"]          # everything unknown is passed to train.py

    if a.suite in ("main", "all"):
        for k in a.horizons:
            for m in a.models:
                for s in a.seeds:
                    run(f"{m}_k{k}_s{s}", "results/main",
                        ["--model", m, "--horizon", str(k), "--seed", str(s),
                         "--epochs", str(a.epochs)], fwd)

    if a.suite in ("ablation", "all"):
        variants = {"base": ["--no-conv", "--no-mlp"], "conv": ["--no-mlp"],
                    "mlp": ["--no-conv"], "conv_mlp": []}
        for name, flags in variants.items():
            for s in a.seeds:
                run(f"minlstm_{name}_k{a.ablation_horizon}_s{s}", "results/ablation",
                    ["--model", "minlstm", "--horizon", str(a.ablation_horizon), "--seed", str(s),
                     "--epochs", str(a.epochs)] + flags, fwd)

    if a.suite == "capacity":                 # not part of "all": it is an exploration, not a paper table
        for L in (2, 3, 4):
            for d in (64, 128):
                for fb in (0.0, 3.0):
                    run(f"minlstm_L{L}_d{d}_fb{int(fb)}_k{a.ablation_horizon}", "results/capacity",
                        ["--model", "minlstm", "--horizon", str(a.ablation_horizon), "--seed", "0",
                         "--layers", str(L), "--d-model", str(d), "--forget-bias", str(fb),
                         "--epochs", str(a.epochs)], fwd)

    if a.suite in ("init", "all"):
        for L in (1, 2, 3):
            for fb in (0.0, 3.0):
                run(f"minlstm_L{L}_fb{int(fb)}_k{a.init_horizon}", "results/init",
                    ["--model", "minlstm", "--horizon", str(a.init_horizon), "--seed", "0",
                     "--layers", str(L), "--forget-bias", str(fb),
                     "--epochs", str(a.init_epochs), "--patience", "999"], fwd)


if __name__ == "__main__":
    main()
