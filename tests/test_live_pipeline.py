"""
End-to-end plumbing test on SYNTHETIC order books (a proof that the code path is consistent, not a result):

  1. streaming features/predictions in LiveScorer == batch features/predictions used in training
  2. fake Kite ticks -> TickHandler -> CSV in the recorder format (dedup, session filter)
  3. recorded CSVs -> load_recorded (day split, per-segment windows) -> train.py --data nse -> checkpoint
  4. checkpoint -> LiveScorer replay -> evaluate_live
  5. smoothed-return labels vs a naive loop

Run:  python -m tests.test_live_pipeline
"""
import os
import subprocess
import sys
import tempfile
from datetime import datetime

import numpy as np
import torch

from live.scorer import LiveScorer
from live.ticks import IST, TickHandler, tick_to_event
from live.ticks import RecordingWriter
from minrnn.data import load_recorded
from minrnn.features import apply_norm, featurize, fit_norm, mid_price
from minrnn.labels import smoothed_return, to_labels
from minrnn.models import build_model, set_inference_mode


def synth_book(n, seed, tick=0.05, p0=1000.0, levels=5, signal=0.35):
    """Random-walk book; the next mid move leans toward the side with more best-level volume."""
    rng = np.random.default_rng(seed)
    mid, out = p0, np.zeros((n, levels, 4))
    av, bv = rng.exponential(300, levels) + 10, rng.exponential(300, levels) + 10
    for t in range(n):
        spread = tick * rng.integers(1, 3)
        bid1, ask1 = round((mid - spread / 2) / tick) * tick, round((mid + spread / 2) / tick) * tick
        if ask1 <= bid1:
            ask1 = bid1 + tick
        for i in range(levels):
            out[t, i] = (ask1 + i * tick, int(av[i]), bid1 - i * tick, int(bv[i]))
        imb = (bv[0] - av[0]) / (bv[0] + av[0])
        p_up = np.clip(0.5 + signal * imb, 0.05, 0.95)
        mid += tick * (1 if rng.random() < p_up else -1) * rng.integers(0, 2)
        av = np.maximum(av * np.exp(rng.normal(0, 0.15, levels)) + rng.exponential(20, levels), 5)
        bv = np.maximum(bv * np.exp(rng.normal(0, 0.15, levels)) + rng.exponential(20, levels), 5)
    return out


def test_labels():
    rng = np.random.default_rng(0)
    mid = 100 + np.cumsum(rng.normal(0, 0.1, 500))
    k = 7
    got = smoothed_return(mid, k)
    for t in (0, 10, 400, 492):
        assert abs(got[t] - (mid[t + 1:t + k + 1].mean() - mid[t]) / mid[t]) < 1e-12
    assert np.isnan(got[-k:]).all() and not np.isnan(got[:-k]).any()
    assert (to_labels(got, 1e-3)[-k:] == -1).all()
    print("labels OK")


def make_ckpt(path, levels, fset, T, tmpfeat):
    cfg = dict(model="minlstm", d_model=16, n_layers=2, expansion=2, dropout=0.0, use_conv=True,
               use_mlp=True, levels=levels, feature_set=fset, window=T, horizon=10,
               n_features=tmpfeat.shape[1])
    torch.manual_seed(0)
    m = build_model("minlstm", n_features=cfg["n_features"], d_model=16, n_layers=2, expansion=2,
                    dropout=0.0, use_conv=True, use_mlp=True)
    mu, sd = fit_norm(tmpfeat)
    torch.save({"model_state": m.state_dict(), "config": cfg, "mu": mu, "sd": sd, "label_thr": 1e-4,
                "source": "nse", "val_f1": 0, "epoch": 0}, path)
    return m, mu, sd


def test_stream_equals_batch(tmp):
    T, levels = 20, 5
    for fset in ("rel", "raw"):
        raw = synth_book(300, 1)
        feats = featurize(raw, levels, fset)
        ck = os.path.join(tmp, f"c_{fset}.pt")
        m, mu, sd = make_ckpt(ck, levels, fset, T, feats)
        m.eval(); set_inference_mode(m, "parallel")
        X = torch.from_numpy(apply_norm(feats, mu, sd))
        with torch.no_grad():
            batch = torch.softmax(m(X.unfold(0, T, 1).transpose(1, 2)), -1).numpy()   # window ends at t = T-1..N-1
        sc = LiveScorer(ck)
        live = []
        for t in range(len(raw)):
            mid, p = sc.push("X", raw[t])
            if p is not None:
                live.append(p)
        live = np.stack(live)
        assert live.shape == batch.shape, (live.shape, batch.shape)
        err = np.abs(live - batch).max()
        assert err < 1e-5, f"{fset}: stream vs batch max diff {err}"
        print(f"stream==batch [{fset}]: max |diff| = {err:.1e}")


def fake_tick(token, ev, ts):
    d = {"buy": [{"price": float(ev[i, 2]), "quantity": int(ev[i, 3]), "orders": 3} for i in range(5)],
         "sell": [{"price": float(ev[i, 0]), "quantity": int(ev[i, 1]), "orders": 3} for i in range(5)]}
    return {"instrument_token": token, "mode": "full", "last_price": float(ev[0, 0]),
            "exchange_timestamp": datetime.fromtimestamp(ts), "depth": d}


def test_handler(tmp):
    raw = synth_book(60, 2)
    ev0 = tick_to_event(fake_tick(1, raw[0], 0))
    assert np.array_equal(ev0, raw[0])
    assert tick_to_event({"instrument_token": 1}) is None                      # quote-mode tick: no depth
    t_in = datetime(2026, 10, 12, 10, 0, 0, tzinfo=IST).timestamp()            # Monday, in session
    t_out = datetime(2026, 10, 12, 8, 0, 0, tzinfo=IST).timestamp()            # pre-market
    rec = os.path.join(tmp, "rec_h")
    h = TickHandler({1: "TEST"}, rec, now_fn=lambda: t_in)
    h.on_ticks([fake_tick(1, raw[0], 0), fake_tick(1, raw[0], 0), fake_tick(1, raw[1], 0)])   # 2nd is a dup
    h.on_ticks([fake_tick(99, raw[2], 0)])                                                    # unknown token
    h.now = lambda: t_out
    h.on_ticks([fake_tick(1, raw[3], 0)])                                                     # out of session
    h.close()
    assert h.counts["TEST"] == 2, h.counts
    lines = open(os.path.join(rec, "TEST_2026-10-12.csv")).read().strip().splitlines()
    assert len(lines) == 3, len(lines)
    print("tick handler OK (dedup, unknown token, session filter, CSV format)")


def test_end_to_end(tmp):
    rec = os.path.join(tmp, "recordings")
    for si, sym in enumerate(["AAA", "BBB"]):
        for d in range(5):
            raw = synth_book(1500, 100 * si + d, p0=500 + 700 * si)
            w = RecordingWriter(rec, sym, f"2026-10-{5 + d:02d}")
            for t in range(len(raw)):
                w.write(1.7e9 + t, raw[t, 0, 0], raw[t], "")
            w.close()
    tr, va, te, info = load_recorded(rec, None, horizon=10, T=50, levels=5, feature_set="rel")
    print("split:", info["split_mode"], f"| windows train/val/test = {len(tr)}/{len(va)}/{len(te)}",
          f"| per-symbol thr={ {k: round(v, 6) for k, v in info['label_thr'].items()} }")
    assert len(tr) > 0 and len(va) > 0 and len(te) > 0
    # no window may straddle two (symbol, day) segments -> every window has constant segment id
    out = os.path.join(tmp, "res")
    cmd = [sys.executable, "train.py", "--data", "nse", "--rec-dir", rec, "--horizon", "10",
           "--window", "50", "--model", "minlstm", "--d-model", "32", "--layers", "2", "--epochs", "8",
           "--batch-size", "128", "--device", "cpu", "--patience", "99", "--out-dir", out, "--tag", "e2e",
           "--lr", "2e-3"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    print("\n".join(l for l in r.stdout.splitlines() if "ep 0" in l or "TEST" in l or "[nse]" in l))
    ck = os.path.join(out, "e2e.pt")
    assert os.path.exists(ck)
    # fine-tune path
    r = subprocess.run(cmd[:-6] + ["--epochs", "1", "--device", "cpu", "--out-dir", out, "--tag", "ft",
                                   "--init-from", ck], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    # replay one recorded day through the live scorer, then evaluate
    pred = os.path.join(tmp, "preds", "p.csv")
    day_file = os.path.join(rec, "AAA_2026-10-09.csv")                         # a test day
    subprocess.run([sys.executable, "-m", "live.replay", "--ckpt", ck, "--source", "rec", "--path", day_file,
                    "--out", pred], check=True, capture_output=True)
    r = subprocess.run([sys.executable, "-m", "live.evaluate_live", "--preds", pred, "--ckpt", ck,
                        "--boot", "200"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    print(r.stdout)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        test_labels()
        test_stream_equals_batch(tmp)
        test_handler(tmp)
        test_end_to_end(tmp)
    print("ALL OK")
