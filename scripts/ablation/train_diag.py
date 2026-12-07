"""
DIAGNOSTIC COPY of train.py (scripts/ablation/train_diag.py). Identical except:
  * --min-epochs N : early stopping cannot trigger before epoch N (default 0 = train.py behaviour)
  * history records the learning rate at the end of each epoch ("lr")
  * sys.path fix so it runs from the repo root
The original train.py is untouched.

Train + evaluate one model on FI-2010 at one horizon with one seed.

  python train.py --model minlstm --horizon 10 --seed 0
  python train.py --model deeplob --horizon 50 --seed 1 --batch-size 64 --lr 1e-3

Writes results/<tag>.json with test Accuracy / Precision / Recall / F1 (macro) and the
per-epoch training history.
"""
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")   # CPU fallback for any missing MPS op

import argparse
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from minrnn.data import load_fi2010, load_recorded
from minrnn.features import n_features as feat_dim
from minrnn.models import build_model, count_params, set_inference_mode


def get_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def evaluate(model, split, device, batch_size=1024, max_samples=None):
    model.eval()
    preds, ys, loss_sum = [], [], 0.0
    for xb, yb in split.batches(batch_size, False, device, max_samples=max_samples):
        logits = model(xb)
        loss_sum += F.cross_entropy(logits, yb, reduction="sum").item()
        preds.append(logits.argmax(-1).cpu())
        ys.append(yb.cpu())
    p, y = torch.cat(preds).numpy(), torch.cat(ys).numpy()
    prec, rec, f1, _ = precision_recall_fscore_support(y, p, average="macro", zero_division=0)
    return {"loss": loss_sum / len(y), "accuracy": accuracy_score(y, p),
            "precision": prec, "recall": rec, "f1": f1,
            "confusion": confusion_matrix(y, p, labels=[0, 1, 2]).tolist()}


def save_ckpt(path, state, args, info, levels, fset, val_f1, epoch):
    """Everything needed to rebuild the model and featurise/normalise a live stream identically."""
    torch.save({"model_state": {k: v.cpu() for k, v in state.items()},
                "config": {"model": args.model, "d_model": args.d_model, "n_layers": args.layers,
                           "expansion": args.expansion, "dropout": args.dropout,
                           "use_conv": not args.no_conv, "use_mlp": not args.no_mlp,
                           "levels": levels, "feature_set": fset, "window": args.window,
                           "horizon": args.horizon, "n_features": info["n_features"]},
                "mu": info["mu"], "sd": info["sd"], "label_thr": info["label_thr"],
                "source": info["source"], "val_f1": val_f1, "epoch": epoch}, path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="minlstm",
                    choices=["minlstm", "mingru", "lstm", "gru", "transformer", "deeplob"])
    ap.add_argument("--horizon", type=int, default=10,
                    help="events ahead; FI-2010 supports 10/20/30/50/100, recorded data any k")
    ap.add_argument("--data", default="fi2010", choices=["fi2010", "nse"])
    ap.add_argument("--levels", type=int, default=None, help="LOB levels used (fi2010: 10, nse: 5)")
    ap.add_argument("--features", default=None, choices=["raw", "rel"],
                    help="raw = FI-2010 columns as-is; rel = scale-free (needed for NSE / transfer)")
    ap.add_argument("--rec-dir", default="recordings", help="--data nse: folder written by the collector")
    ap.add_argument("--symbols", nargs="*", default=None, help="--data nse: restrict to these symbols")
    ap.add_argument("--stat-frac", type=float, default=1 / 3,
                    help="--data nse: target share of 'stationary' labels used to fit the threshold")
    ap.add_argument("--init-from", default=None,
                    help="checkpoint (.pt) to initialise weights from (fine-tuning); the architecture "
                         "and feature set must match; normalisation is re-fitted on the new data")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-dir", default="data/fi2010")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--device", default="auto")
    # architecture (paper App. C.2/C.3 style; sizes chosen for a small LOB problem)
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--expansion", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--no-conv", action="store_true")
    ap.add_argument("--no-mlp", action="store_true")
    ap.add_argument("--forget-bias", type=float, default=0.0, help="added to minLSTM forget bias")
    ap.add_argument("--window", type=int, default=100)
    # optimisation (paper LRA recipe: AdamW, 10%% linear warm-up, cosine annealing)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--patience", type=int, default=5, help="early stopping on val macro-F1")
    ap.add_argument("--min-epochs", type=int, default=0, help="no early stop before this epoch")
    ap.add_argument("--max-train-samples", type=int, default=None, help="per-epoch subsample")
    ap.add_argument("--max-val-samples", type=int, default=None)
    ap.add_argument("--max-test-samples", type=int, default=None, help="smoke tests only")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--eval-mode", default="parallel", choices=["sequential", "parallel"],
                    help="minRNN mode at val/test time. Outputs are identical (max logit diff ~1e-6, "
                         "see tests); parallel is much faster on GPU/MPS")
    args = ap.parse_args(argv)

    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = get_device(args.device)

    tag = args.tag or f"{args.model}_k{args.horizon}_s{args.seed}"
    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f"{tag}.json")
    ckpt_path = os.path.join(args.out_dir, f"{tag}.pt")

    if args.data == "fi2010":
        levels, fset = args.levels or 10, args.features or "raw"
        train, val, test, info = load_fi2010(args.data_dir, args.horizon, args.window,
                                             levels=levels, feature_set=fset)
    else:
        levels, fset = args.levels or 5, args.features or "rel"
        train, val, test, info = load_recorded(args.rec_dir, args.symbols, args.horizon, args.window,
                                               levels, fset, args.stat_frac)
        print(f"[nse] symbols={info['symbols']} days={info['days']} split: {info['split_mode']}; "
              f"label thresholds (per symbol, |return| over k events): "
              + ", ".join(f"{k}={v:.2e}" for k, v in info["label_thr"].items()), flush=True)
    if args.model == "deeplob" and (levels != 10 or fset != "raw"):
        raise SystemExit("deeplob needs --levels 10 --features raw (FI-2010 only)")
    n_feat = feat_dim(levels, fset)
    assert info["n_features"] == n_feat, (info["n_features"], n_feat)

    model = build_model(args.model, n_features=n_feat, d_model=args.d_model, n_layers=args.layers,
                        expansion=args.expansion, dropout=args.dropout,
                        use_conv=not args.no_conv, use_mlp=not args.no_mlp,
                        forget_bias=args.forget_bias).to(device)
    if args.init_from:
        ck = torch.load(args.init_from, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state"])
        print(f"[{tag}] initialised from {args.init_from}", flush=True)
    set_inference_mode(model, args.eval_mode)
    n_params = count_params(model)
    print(f"[{tag}] device={device} params={n_params:,} train={len(train):,} "
          f"val={len(val):,} test={len(test):,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    n_per_epoch = min(len(train), args.max_train_samples or len(train))
    total_steps = args.epochs * math.ceil(n_per_epoch / args.batch_size)
    warm = max(1, int(0.1 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm))))

    gen = torch.Generator().manual_seed(args.seed)
    best_f1, best_state, bad, history, step = -1.0, None, 0, [], 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        te, tl, tn = time.time(), 0.0, 0
        for xb, yb in train.batches(args.batch_size, True, device, gen, args.max_train_samples):
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            opt.step()
            sched.step()
            step += 1
            tl += loss.item() * len(yb)
            tn += len(yb)
        v = evaluate(model, val, device, max_samples=args.max_val_samples)
        history.append({"epoch": epoch, "step": step, "train_loss": tl / tn,
                        "val_loss": v["loss"], "val_acc": v["accuracy"], "val_f1": v["f1"],
                        "epoch_sec": time.time() - te, "lr": opt.param_groups[0]["lr"]})
        print(f"[{tag}] ep {epoch:02d} train_loss {tl/tn:.4f} val_loss {v['loss']:.4f} "
              f"val_acc {v['accuracy']:.4f} val_f1 {v['f1']:.4f} ({time.time()-te:.0f}s)",
              flush=True)
        if v["f1"] > best_f1:
            best_f1, bad = v["f1"], 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
            save_ckpt(ckpt_path, best_state, args, info, levels, fset, best_f1, epoch)
        else:
            bad += 1
            if bad >= args.patience and epoch >= args.min_epochs:
                print(f"[{tag}] early stop at epoch {epoch}", flush=True)
                break

    model.load_state_dict(best_state)
    res = evaluate(model, test, device, max_samples=args.max_test_samples)
    out = {"tag": tag, "model": args.model, "horizon": args.horizon, "seed": args.seed,
           "params": n_params, "best_val_f1": best_f1, "train_sec": time.time() - t0,
           "test": res, "history": history, "args": vars(args), "levels": levels,
           "features": fset, "data": args.data, "label_thr": info["label_thr"],
           "checkpoint": ckpt_path}
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"[{tag}] TEST acc {res['accuracy']:.4f} prec {res['precision']:.4f} "
          f"rec {res['recall']:.4f} f1 {res['f1']:.4f}", flush=True)
    return out


if __name__ == "__main__":
    main()
