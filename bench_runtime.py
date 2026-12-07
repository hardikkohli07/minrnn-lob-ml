"""
Inference runtime, analogue of the paper's Figures 3 & 4 (App. D.2), plus per-event streaming
latency (the relevant number for a live order book: one new LOB update -> one prediction).

  python bench_runtime.py                     # auto device
  python bench_runtime.py --device cpu --runs 20
Outputs results/runtime.json and results/runtime.png
"""
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import argparse
import json
import time

import torch

from minrnn.models import build_model, set_inference_mode
from train import get_device


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def timeit(fn, dev, runs):
    for _ in range(3):
        fn()
    sync(dev)
    ts = []
    for _ in range(runs):
        t = time.perf_counter()
        fn()
        sync(dev)
        ts.append(time.perf_counter() - t)
    ts.sort()
    return ts[len(ts) // 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--batch-sizes", nargs="+", type=int, default=[8, 16, 32, 64])
    ap.add_argument("--lengths", nargs="+", type=int, default=[100, 250, 500, 1000, 2000])
    a = ap.parse_args()
    dev = get_device(a.device)
    models = ["mingru", "gru", "minlstm", "lstm"]
    res = {"device": str(dev), "context": {}, "streaming_ms": {}}

    # (1) process a context of L events in one call (minRNNs: parallel scan; LSTM/GRU: cuDNN/ATen loop)
    for m in models:
        net = build_model(m).to(dev).eval()
        set_inference_mode(net, "parallel")
        for B in a.batch_sizes:
            for L in a.lengths:
                x = torch.randn(B, L, 40, device=dev)
                t = timeit(lambda: net(x), dev, a.runs)
                res["context"].setdefault(m, {}).setdefault(str(B), {})[str(L)] = t
                print(f"context {m:8s} B={B:3d} L={L:5d}: {t*1e3:8.2f} ms", flush=True)

    # (2) streaming: per-event update of the recurrent state (single layer cell, B=1)
    from minrnn.cells import MinGRU, MinLSTM
    H, D = 128, 64
    cells = {"minGRU": MinGRU(D, H), "minLSTM": MinLSTM(D, H),
             "GRUCell": torch.nn.GRUCell(D, H), "LSTMCell": torch.nn.LSTMCell(D, H)}
    for name, c in cells.items():
        c = c.to(dev).eval()
        x = torch.randn(1, 1, D, device=dev)
        if name.startswith("min"):
            h = torch.zeros(1, 1, H, device=dev)
            fn = lambda: c.step(x, h)
        elif name == "LSTMCell":
            hc = (torch.zeros(1, H, device=dev), torch.zeros(1, H, device=dev))
            fn = lambda: c(x[:, 0], hc)
        else:
            h = torch.zeros(1, H, device=dev)
            fn = lambda: c(x[:, 0], h)
        res["streaming_ms"][name] = timeit(fn, dev, max(a.runs, 200)) * 1e3
        print(f"streaming {name:8s}: {res['streaming_ms'][name]:.4f} ms / event", flush=True)

    os.makedirs("results", exist_ok=True)
    json.dump(res, open("results/runtime.json", "w"), indent=1)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(2, 2, figsize=(9, 6.5))
        style = {"mingru": ("C0", "-"), "gru": ("C0", "--"), "minlstm": ("C1", "-"), "lstm": ("C1", "--")}
        label = {"mingru": "minGRU", "gru": "GRU", "minlstm": "minLSTM", "lstm": "LSTM"}
        for ax, B in zip(axs.flat, a.batch_sizes):
            for m in models:
                ys = [res["context"][m][str(B)][str(L)] for L in a.lengths]
                ax.plot(a.lengths, ys, color=style[m][0], ls=style[m][1], label=label[m])
            ax.set_yscale("log"); ax.set_title(f"Batch Size = {B}")
            ax.set_xlabel("Number of Events (context)"); ax.set_ylabel("Runtime (s)"); ax.legend(fontsize=8)
        fig.suptitle(f"Inference runtime with context ({dev})")
        fig.tight_layout(); fig.savefig("results/runtime.png", dpi=130)
        print("saved results/runtime.png")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
