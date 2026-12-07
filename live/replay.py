"""
Run the live scoring path offline on recorded data, producing the same prediction log a live run would.

  python -m live.replay --ckpt results/x.pt --source fi2010 --max-events 20000 --out live_preds/fi_replay.csv
  python -m live.replay --ckpt results/x.pt --source rec --path recordings/INFY_2026-10-12.csv --out live_preds/...

--source fi2010 only makes sense for checkpoints trained on FI-2010 (its prices are normalised constants).
"""
import argparse
import os

import numpy as np

from minrnn.data import TEST_FILES
from minrnn.features import valid_rows
from .scorer import LiveScorer


def fi2010_events(data_dir, levels):
    te = np.concatenate([np.load(os.path.join(data_dir, f)) for f in TEST_FILES], axis=1)
    raw = te[:40].T.astype(np.float64).reshape(-1, 10, 4)[:, :levels]
    return "FI2010", np.arange(len(raw), dtype=np.float64), raw


def recording_events(path, levels):
    from minrnn.data import _name_parts, read_recording
    sym, _ = _name_parts(path)
    ts, raw = read_recording(path, levels)
    return sym, ts, raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--source", choices=["fi2010", "rec"], required=True)
    ap.add_argument("--path", default=None)
    ap.add_argument("--data-dir", default="data/fi2010")
    ap.add_argument("--max-events", type=int, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    sc = LiveScorer(a.ckpt)
    if a.source == "fi2010":
        if sc.ck["source"] != "fi2010":
            raise SystemExit("this checkpoint was not trained on FI-2010")
        sym, ts, raw = fi2010_events(a.data_dir, sc.levels)
    else:
        sym, ts, raw = recording_events(a.path, sc.levels)
    n = len(raw) if a.max_events is None else min(a.max_events, len(raw))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        f.write("ts_recv,symbol,mid,p_up,p_stat,p_down\n")
        for i in range(n):
            mid, probs = sc.push(sym, raw[i])
            if mid is None:
                continue
            p = ["", "", ""] if probs is None else [f"{x:.6f}" for x in probs]
            f.write(",".join([f"{ts[i]:.6f}", sym, f"{mid:.8f}"] + p) + "\n")
    print(f"scored {n} events -> {a.out}")


if __name__ == "__main__":
    main()
