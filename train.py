"""
Train + evaluate one model on FI-2010 at one horizon with one seed.

  python train.py --model minlstm --horizon 10 --seed 0
  python train.py --model deeplob --horizon 50 --seed 1 --batch-size 64 --lr 1e-3

Writes results/<tag>.json with test Accuracy / Precision / Recall / F1 (macro), MCC, per-class
metrics and the per-epoch training history.

Data protocol (default = historical, bit-identical to the original experiments):
  python train.py ... --protocol days6_7_8-10 --label-alignment realigned --purge conservative
uses the corrected protocol from the 2026-12 data audit (results/data_audit/DATA_AUDIT.md):
train days 1-6, validation day 7, test days 8-10, windows built inside each stock x day segment,
labels re-aligned so their support lies after the window, horizon-dependent purge at segment ends.
Progress (batch counter, loss, it/s, ETA) is printed live while training.
"""
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")   # CPU fallback for any missing MPS op

import argparse
import json
import math
import sys
import time
import warnings
warnings.filterwarnings("ignore", message="Using padding='same'")

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, confusion_matrix, matthews_corrcoef,
                             precision_recall_fscore_support)

from minrnn.data import load_fi2010, load_recorded
from minrnn.features import n_features as feat_dim
from minrnn.protocols import load_fi2010_protocol, load_day_segments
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
    pc, rc, fc, sup = precision_recall_fscore_support(y, p, labels=[0, 1, 2], zero_division=0)
    return {"loss": loss_sum / len(y), "accuracy": accuracy_score(y, p),
            "precision": prec, "recall": rec, "f1": f1, "mcc": float(matthews_corrcoef(y, p)),
            "per_class": {"labels": ["up", "stationary", "down"], "precision": pc.tolist(),
                          "recall": rc.tolist(), "f1": fc.tolist(), "support": sup.tolist()},
            "confusion": confusion_matrix(y, p, labels=[0, 1, 2]).tolist()}


class Progress:
    """Live training progress: an updating line on a terminal, periodic lines when piped to a log."""

    def __init__(self, tag, epoch, n_epochs, total, enabled=True):
        self.tag, self.epoch, self.n_epochs, self.total = tag, epoch, n_epochs, max(1, total)
        # live line on whichever stream is a terminal (stderr stays on screen when stdout is piped to tee)
        self.out = sys.stderr if sys.stderr.isatty() else sys.stdout
        self.t0, self.tty, self.enabled = time.time(), self.out.isatty(), enabled
        self.next_pct = 10

    def update(self, i, loss, lr):
        if not self.enabled:
            return
        el = time.time() - self.t0
        rate = i / el if el > 0 else 0.0
        eta = (self.total - i) / rate if rate > 0 else 0.0
        pct = 100 * i / self.total
        msg = (f"ep {self.epoch}/{self.n_epochs} {i}/{self.total} {pct:3.0f}% loss {loss:.4f} "
               f"lr {lr:.1e} {rate:4.1f}it/s ETA {eta:3.0f}s")          # < 80 chars: no wrapping
        if not self.tty:
            msg = f"[{self.tag}] " + msg
        if self.tty:
            if i % 5 == 0 or i == self.total:
                print("\r" + msg, end="", flush=True, file=self.out)
        elif pct >= self.next_pct or i == self.total:
            print(msg, flush=True, file=self.out)
            self.next_pct += 10

    def close(self):
        if self.enabled and self.tty:          # wipe the live line so only the epoch table remains
            print("\r" + " " * 79 + "\r", end="", flush=True, file=self.out)


def save_ckpt(path, state, args, info, levels, fset, val_f1, epoch):
    """Everything needed to rebuild the model and featurise/normalise a live stream identically."""
    torch.save({"model_state": {k: v.cpu() for k, v in state.items()},
                "config": {"model": args.model, "d_model": args.d_model, "n_layers": args.layers,
                           "expansion": args.expansion, "dropout": args.dropout,
                           "use_conv": not args.no_conv, "use_mlp": not args.no_mlp,
                           "levels": levels, "feature_set": fset, "window": args.window,
                           "horizon": args.horizon, "n_features": info["n_features"],
                           "use_last_rows": args.use_last_rows, "mlp_rows": args.mlp_rows,
                           "mlp_hidden": args.mlp_hidden, "select_by": args.select_by},
                "mu": info["mu"], "sd": info["sd"], "label_thr": info["label_thr"],
                "source": info["source"], "val_f1": val_f1, "epoch": epoch}, path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="minlstm",
                    choices=["minlstm", "mingru", "lstm", "gru", "transformer", "deeplob", "mlp"])
    ap.add_argument("--horizon", type=int, default=10,
                    help="events ahead; FI-2010 supports 10/20/30/50/100, recorded data any k")
    ap.add_argument("--data", default="fi2010", choices=["fi2010", "nse"])
    ap.add_argument("--levels", type=int, default=None, help="LOB levels used (fi2010: 10, nse: 5)")
    ap.add_argument("--features", default=None, choices=["raw", "rel", "f1", "f2", "f3"],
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
    ap.add_argument("--protocol", default="historical",
                    choices=["historical", "days6_7_8-10", "days7_8_9-10"],
                    help="FI-2010 split; historical = original 80/20 cut (default, reproducibility)")
    ap.add_argument("--label-alignment", default="shipped", choices=["shipped", "realigned", "forward"],
                    help="realigned = shipped label read from row t+s (audit fix); forward = recomputed from "
                         "mid-prices, strictly forward-looking, threshold fitted on training windows")
    ap.add_argument("--loss", default="ce", choices=["ce", "ce_isqrt", "ce_inv", "logit_adjusted"],
                    help="ce (default) | class-weighted CE with w_c ~ n_c^-1/2 or n_c^-1 (training counts, "
                         "normalised to mean 1) | Menon et al. ICLR 2021 logit-adjusted CE (z_c + tau*log pi_c)")
    ap.add_argument("--la-tau", type=float, default=1.0, help="tau for --loss logit_adjusted")
    ap.add_argument("--optimizer", default="adamw_cosine", choices=["adamw_cosine", "adam"],
                    help="adamw_cosine (default: AdamW + 10%% warm-up + cosine) | adam: plain Adam, constant lr "
                         "(DeepLOB paper / official code recipe)")
    ap.add_argument("--adam-eps", type=float, default=1e-8, help="Adam epsilon (DeepLOB paper: 1)")
    ap.add_argument("--gate", action="append", default=[],
                    help="go/no-go checkpoint EPOCH:MAX_VAL_NLL, e.g. --gate 20:0.7014; repeatable")
    ap.add_argument("--gate-action", default="warn", choices=["warn", "stop"],
                    help="what to do when a gate fails: print a NO-GO line (warn) or stop training (stop)")
    ap.add_argument("--clean", action="store_true", help="compact table-style terminal output")
    ap.add_argument("--select-by", default="val_f1", choices=["val_f1", "val_nll", "val_acc"],
                    help="checkpoint selection / early stopping: validation argmax macro-F1 (default, historical) "
                         "or validation NLL (recommended with standard CE + post-hoc decision offsets)")
    ap.add_argument("--use-last-rows", type=int, default=None,
                    help="information control: model sees only the last N rows of each (identical) window")
    ap.add_argument("--mlp-rows", type=int, default=1, help="--model mlp: rows flattened into the input")
    ap.add_argument("--mlp-hidden", type=int, default=128, help="--model mlp: hidden width")
    ap.add_argument("--no-test", action="store_true",
                    help="skip the final test evaluation (use during model optimisation)")
    ap.add_argument("--purge", default="conservative",
                    choices=["none", "empirical", "nominal", "conservative"],
                    help="non-historical protocols: label-support purge at every segment end")
    ap.add_argument("--day-segments", default="data_official/day_segments.json",
                    help="stock x day segments of Train_CF_7 recovered from the official folds")
    ap.add_argument("--no-progress", action="store_true", help="disable live batch progress")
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
        if args.protocol == "historical":
            if args.label_alignment != "shipped":
                raise SystemExit("--protocol historical keeps the shipped labels; use another protocol")
            train, val, test, info = load_fi2010(args.data_dir, args.horizon, args.window,
                                                 levels=levels, feature_set=fset)
            info["protocol"] = "historical"
        else:
            segs = load_day_segments(args.day_segments) if args.protocol == "days6_7_8-10" else None
            train, val, test, info = load_fi2010_protocol(
                args.data_dir, args.horizon, args.window, protocol=args.protocol, purge=args.purge,
                day_segments=segs, levels=levels, feature_set=fset,
                label_alignment=args.label_alignment)
            print(f"[data] protocol={args.protocol} labels={args.label_alignment} "
                  f"(shift {info['label_shift_rows']} rows) purge={args.purge} "
                  f"({info['purge_rows']} rows/segment)", flush=True)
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
                        forget_bias=args.forget_bias, use_last_rows=args.use_last_rows,
                        mlp_rows=args.mlp_rows, mlp_hidden=args.mlp_hidden).to(device)
    if args.init_from:
        ck = torch.load(args.init_from, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state"])
        print(f"[{tag}] initialised from {args.init_from}", flush=True)
    set_inference_mode(model, args.eval_mode)
    n_params = count_params(model)
    print(f"[{tag}] device={device} params={n_params:,} train={len(train):,} "
          f"val={len(val):,} test={len(test):,}", flush=True)

    # class frequencies from TRAINING windows only
    ytr_all = train.labels[train.index]
    counts = torch.bincount(ytr_all, minlength=3).double()
    prior = counts / counts.sum()
    class_w, la_off = None, None
    if args.loss in ("ce_isqrt", "ce_inv"):
        w = counts.pow(-0.5 if args.loss == "ce_isqrt" else -1.0)
        class_w = (w / w.mean()).float().to(device)
    elif args.loss == "logit_adjusted":
        la_off = (args.la_tau * prior.log()).float().to(device)
    print(f"[{tag}] loss={args.loss} train prior={[round(float(x), 4) for x in prior]} "
          f"class_w={None if class_w is None else [round(float(x), 3) for x in class_w]} "
          f"la_offset={None if la_off is None else [round(float(x), 3) for x in la_off]}", flush=True)

    def train_loss(logits, yb):
        if la_off is not None:        # Menon et al.: CE on z_c + tau*log(pi_c); inference uses plain z
            return F.cross_entropy(logits + la_off, yb)
        return F.cross_entropy(logits, yb, weight=class_w)

    n_per_epoch = min(len(train), args.max_train_samples or len(train))
    total_steps = args.epochs * math.ceil(n_per_epoch / args.batch_size)
    if args.optimizer == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=args.lr, eps=args.adam_eps)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        warm = max(1, int(0.1 * total_steps))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / warm if s < warm
            else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm))))
    gates = {int(g.split(":")[0]): float(g.split(":")[1]) for g in args.gate}
    best_nll, best_nll_ep = math.inf, 0
    nll_ckpt = ckpt_path[:-3] + "_bestnll.pt"
    if args.clean:
        print("─" * 78)
        print(f" {tag}   model={args.model} features={fset} params={n_params:,}")
        print(f" optimizer={args.optimizer} lr={args.lr:g} eps={args.adam_eps:g} batch={args.batch_size} "
              f"clip={args.clip:g} epochs≤{args.epochs} patience={args.patience} select={args.select_by}")
        print(f" windows train={len(train):,} val={len(val):,}   gates: "
              + (", ".join(f"ep{e}: val NLL ≤ {v:.4f}" for e, v in sorted(gates.items())) or "none"))
        print("─" * 78)
        print(f" {'epoch':>7} │ {'train loss':>10} │ {'val NLL':>8} │ {'val acc':>7} │ {'val F1':>6} │ "
              f"{'best NLL (ep)':>14} │ {'time':>5}")
        print("─" * 78, flush=True)

    gen = torch.Generator().manual_seed(args.seed)
    best_f1, best_state, bad, history, step = -math.inf, None, 0, [], 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        te, tl, tn = time.time(), 0.0, 0
        prog = Progress(tag, epoch, args.epochs, math.ceil(n_per_epoch / args.batch_size),
                        enabled=not args.no_progress)
        for bi, (xb, yb) in enumerate(train.batches(args.batch_size, True, device, gen,
                                                    args.max_train_samples), 1):
            loss = train_loss(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            opt.step()
            sched.step()
            step += 1
            tl += loss.item() * len(yb)
            tn += len(yb)
            prog.update(bi, tl / tn, opt.param_groups[0]["lr"])
        prog.close()
        v = evaluate(model, val, device, max_samples=args.max_val_samples)
        history.append({"epoch": epoch, "step": step, "train_loss": tl / tn,
                        "val_loss": v["loss"], "val_acc": v["accuracy"], "val_f1": v["f1"],
                        "epoch_sec": time.time() - te})
        new_nll = v["loss"] < best_nll
        if new_nll:
            best_nll, best_nll_ep = v["loss"], epoch
            if args.select_by != "val_nll":     # always keep the best-NLL checkpoint too
                save_ckpt(nll_ckpt, {k: t.detach().clone() for k, t in model.state_dict().items()},
                          args, info, levels, fset, -best_nll, epoch)
        if args.clean:
            print(f" {epoch:>3}/{args.epochs:<3} │ {tl/tn:>10.4f} │ {v['loss']:>8.4f} │ {v['accuracy']:>7.4f} │ "
                  f"{v['f1']:>6.4f} │ {best_nll:>8.4f} ({best_nll_ep:>3}) │ {time.time()-te:>4.0f}s"
                  + ("  ◆" if new_nll else ""), flush=True)
        else:
            print(f"[{tag}] ep {epoch:02d}/{args.epochs} train_loss {tl/tn:.4f} val_loss {v['loss']:.4f} "
                  f"val_acc {v['accuracy']:.4f} val_f1 {v['f1']:.4f} ({time.time()-te:.0f}s)",
                  flush=True)
        score = {"val_f1": v["f1"], "val_nll": -v["loss"], "val_acc": v["accuracy"]}[args.select_by]
        if score > best_f1:
            best_f1, bad = score, 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
            save_ckpt(ckpt_path, best_state, args, info, levels, fset, best_f1, epoch)
        else:
            bad += 1
        if epoch in gates:
            ok = best_nll <= gates[epoch]
            line = (f" ▶ checkpoint ep {epoch}: best val NLL {best_nll:.4f} (ep {best_nll_ep}) vs gate "
                    f"{gates[epoch]:.4f} → {'GO' if ok else 'NO-GO'}")
            print("─" * 78 + "\n" + line + "\n" + "─" * 78, flush=True)
            history[-1]["gate"] = {"limit": gates[epoch], "best_nll": best_nll, "pass": ok}
            if not ok and args.gate_action == "stop":
                print(f"[{tag}] stopped: failed gate at epoch {epoch}", flush=True)
                break
        if bad >= args.patience:
            print(f"[{tag}] early stop at epoch {epoch} (no {args.select_by} improvement for "
                  f"{args.patience} epochs)", flush=True)
            break

    model.load_state_dict(best_state)
    res = None if args.no_test else evaluate(model, test, device, max_samples=args.max_test_samples)
    best_val = evaluate(model, val, device, max_samples=args.max_val_samples)
    out = {"tag": tag, "model": args.model, "horizon": args.horizon, "seed": args.seed,
           "params": n_params, "best_val_f1": best_f1, "select_by": args.select_by, "train_sec": time.time() - t0,
           "test": res, "best_val": best_val, "history": history, "loss": args.loss,
           "best_val_nll": best_nll, "best_val_nll_epoch": best_nll_ep,
           "checkpoint_best_nll": ckpt_path if args.select_by == "val_nll" else nll_ckpt,
           "class_weights": None if class_w is None else class_w.tolist(),
           "logit_adjust_offset": None if la_off is None else la_off.tolist(), "train_prior": prior.tolist(), "args": vars(args), "levels": levels,
           "features": fset, "data": args.data, "label_thr": info["label_thr"],
           "protocol": info.get("protocol"), "label_alignment": info.get("label_alignment", "shipped"),
           "purge_rows": info.get("purge_rows", 0), "n_windows": {"train": len(train), "val": len(val),
                                                                  "test": len(test)},
           "checkpoint": ckpt_path}
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"[{tag}] best VAL acc {best_val['accuracy']:.4f} f1 {best_val['f1']:.4f} mcc {best_val['mcc']:.4f}",
          flush=True)
    if res is not None:
        print(f"[{tag}] TEST acc {res['accuracy']:.4f} prec {res['precision']:.4f} "
              f"rec {res['recall']:.4f} f1 {res['f1']:.4f} mcc {res['mcc']:.4f}", flush=True)
    else:
        print(f"[{tag}] test not evaluated (--no-test)", flush=True)
    return out


if __name__ == "__main__":
    main()
