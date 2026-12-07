"""
Pre-flight verification for the minLSTM Conv4/MLP ablation (k=10, seed 0).
Read-only with respect to the original code and results: it only imports the existing modules and
re-evaluates the existing A0 checkpoint. Output goes to stdout (tee it into verification.log).

  .venv/bin/python scripts/ablation/verify.py | tee results/_archive_historical/ablation_k10_s0/verification.log
"""
import os
import sys

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import json
import platform

import numpy as np
import sklearn
import torch
import torch.nn as nn
import torch.nn.functional as F

from minrnn.data import load_fi2010
from minrnn.models import build_model, count_params, set_inference_mode
from train import evaluate

from macs import count_macs  # noqa: E402  (scripts/ablation/macs.py)

VARIANTS = {  # id: (use_conv, use_mlp, expected params)
    "A0_baseline": (True, True, 136_707),
    "A1_no_mlp": (True, False, 70_275),
    "A2_no_conv": (False, True, 136_067),
    "A3_no_mlp_no_conv": (False, False, 69_635),
}
OK = True


def check(cond, msg):
    global OK
    print(("  [PASS] " if cond else "  [FAIL] ") + msg, flush=True)
    OK &= bool(cond)


def build(use_conv, use_mlp):
    torch.manual_seed(0)
    return build_model("minlstm", n_features=40, d_model=64, n_layers=2, expansion=2, dropout=0.1,
                       use_conv=use_conv, use_mlp=use_mlp, forget_bias=0.0)


def main():
    print("=" * 78)
    print("ENVIRONMENT")
    print(f"  python {platform.python_version()}  torch {torch.__version__}  numpy {np.__version__}  "
          f"sklearn {sklearn.__version__}  platform {platform.platform()}")
    print(f"  mps built={torch.backends.mps.is_built()} available={torch.backends.mps.is_available()}")
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"  device used for MPS checks: {dev}")

    # ------------------------------------------------------------------ data
    print("=" * 78)
    print("DATA (FI-2010 NoAuction/DecPre, k=10, T=100, raw 40 features, historical loader)")
    train, val, test, info = load_fi2010("data/fi2010", 10, 100, levels=10, feature_set="raw")
    for name, s in (("train", train), ("val", val), ("test", test)):
        y = s.labels[s.index]
        counts = torch.bincount(y, minlength=3).tolist()
        print(f"  {name:5s}: raw rows={s.X.shape[0]:,} feats={s.X.shape[1]} windows={len(s):,} "
              f"labels(up/stat/down)={counts}  X finite={bool(torch.isfinite(s.X).all())}")
    check(info["n_features"] == 40, "40 input features")
    check(np.isfinite(info["mu"]).all() and np.isfinite(info["sd"]).all(), "normalisation constants finite")
    xb, yb = next(train.batches(8, False, "cpu"))
    check(tuple(xb.shape) == (8, 100, 40), f"train batch shape {tuple(xb.shape)} == (8, 100, 40)")
    tr_mean = train.X.mean(0).abs().max().item()
    print(f"  max |mean| of z-scored train features = {tr_mean:.2e} (should be ~0)")
    print("  NOTE: loader passes no segment ids -> windows may straddle stock/day/test-file boundaries;")
    print("        last training labels look k events into the validation period (no gap). Historical")
    print("        protocol kept unchanged on purpose (separate leakage audit in progress).")

    # ------------------------------------------------------------------ A0 checkpoint reproduction
    print("=" * 78)
    print("A0 HISTORICAL CHECKPOINT RE-EVALUATION (results/_archive_historical/main/minlstm_k10_s0.pt)")
    ck = torch.load("results/_archive_historical/main/minlstm_k10_s0.pt", map_location="cpu", weights_only=False)
    hist = json.load(open("results/_archive_historical/main/minlstm_k10_s0.json"))
    print(f"  ckpt config: {ck['config']}  epoch={ck['epoch']} val_f1={ck['val_f1']:.6f}")
    check(np.allclose(ck["mu"], info["mu"]) and np.allclose(ck["sd"], info["sd"]),
          "checkpoint normalisation constants == freshly fitted ones (data unchanged)")
    m0 = build(True, True)
    m0.load_state_dict(ck["model_state"])
    m0 = m0.to(dev)
    set_inference_mode(m0, "parallel")
    v = evaluate(m0, val, dev)
    t = evaluate(m0, test, dev)
    print(f"  val : f1={v['f1']:.6f} acc={v['accuracy']:.6f}   (json best_val_f1={hist['best_val_f1']:.6f})")
    print(f"  test: f1={t['f1']:.6f} acc={t['accuracy']:.6f}   (json f1={hist['test']['f1']:.6f} "
          f"acc={hist['test']['accuracy']:.6f})")
    print(f"  test confusion now : {t['confusion']}")
    print(f"  test confusion json: {hist['test']['confusion']}")
    diff = np.abs(np.array(t["confusion"]) - np.array(hist["test"]["confusion"])).sum()
    check(abs(v["f1"] - hist["best_val_f1"]) < 1e-3, "val F1 reproduces within 0.1 pp")
    check(diff <= 20, f"test confusion reproduces (total abs cell difference = {diff})")

    # ------------------------------------------------------------------ per-variant checks
    for vid, (uc, um, exp) in VARIANTS.items():
        print("=" * 78)
        print(f"{vid}: use_conv={uc} use_mlp={um}")
        m = build(uc, um)
        n = count_params(m)
        check(n == exp, f"trainable params {n:,} == expected {exp:,}")
        print(m)
        keys = list(m.state_dict().keys())
        has_conv = any(".conv." in k for k in keys)
        has_mlp = any(".mlp." in k or ".norm2." in k for k in keys)
        check(has_conv == uc, f"conv parameters present={has_conv}")
        check(has_mlp == um, f"mlp/norm2 parameters present={has_mlp}")
        for b in m.blocks:
            check(isinstance(b.conv, nn.Identity) != uc, f"block.conv is {type(b.conv).__name__}")
            check(b.use_mlp == um and hasattr(b, "mlp") == um, f"block.use_mlp={b.use_mlp}, has mlp attr={hasattr(b, 'mlp')}")
        macs = count_macs(m)
        print(f"  MACs/window (Linear+Conv1d, 100 events, head once) = {macs['total']:,}")
        for k2, v2 in macs["by_module"].items():
            print(f"      {k2:28s} {v2:>12,}")
        # forward / backward on CPU and MPS (train mode)
        for d in ("cpu", dev.type):
            mm = build(uc, um).to(d).train()
            x = torch.randn(8, 100, 40, device=d)
            y = torch.randint(0, 3, (8,), device=d)
            out = mm(x)
            loss = F.cross_entropy(out, y)
            loss.backward()
            gfin = all(p.grad is not None and torch.isfinite(p.grad).all() for p in mm.parameters())
            check(tuple(out.shape) == (8, 3) and torch.isfinite(out).all() and torch.isfinite(loss),
                  f"[{d}] in (8,100,40) -> out {tuple(out.shape)}, loss {loss.item():.4f} finite")
            check(gfin, f"[{d}] all {sum(1 for _ in mm.parameters())} parameter grads exist and are finite")
        # also on real data
        mm = build(uc, um).to(dev).train()
        out = mm(xb.to(dev))
        F.cross_entropy(out, yb.to(dev)).backward()
        check(torch.isfinite(out).all(), "[real data batch] logits finite")
        # parallel vs sequential (eval mode)
        for d, dt in (("cpu", torch.float64), (dev.type, torch.float32)):
            mm = build(uc, um).to(d, dt).eval()
            x = (xb.to(d, dt) if d != "cpu" or dt != torch.float64 else xb.double())
            with torch.no_grad():
                set_inference_mode(mm, "parallel")
                lp = mm(x)
                set_inference_mode(mm, "sequential")
                ls = mm(x)
            err = (lp - ls).abs().max().item()
            tol = 1e-9 if dt == torch.float64 else 1e-4
            check(err < tol, f"[{d} {str(dt)[6:]}] eval max|parallel - sequential| logits = {err:.2e} (< {tol:g})")
        # trained A0 weights: parallel vs sequential on real data
        if vid == "A0_baseline":
            with torch.no_grad():
                set_inference_mode(m0, "parallel"); lp = m0.eval()(xb.to(dev))
                set_inference_mode(m0, "sequential"); ls = m0(xb.to(dev))
            set_inference_mode(m0, "parallel")
            check((lp - ls).abs().max().item() < 1e-4,
                  f"[trained A0, {dev.type}] max|parallel - sequential| = {(lp - ls).abs().max().item():.2e}")

    print("=" * 78)
    print("OVERALL:", "ALL CHECKS PASSED" if OK else "SOME CHECKS FAILED")
    return 0 if OK else 1


if __name__ == "__main__":
    sys.exit(main())
