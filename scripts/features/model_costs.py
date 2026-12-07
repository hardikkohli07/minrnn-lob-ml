"""
Parameter counts, MAC estimates and software latency for every checkpoint in a run directory (no data needed).

MAC convention (multiply-accumulates of weight layers only; biases, norms, activations, element-wise gate/scan
arithmetic not counted, as in scripts/ablation/macs.py):
  Linear / Conv1d / Conv2d : weights x activations, as executed on one (1, T, F) window.
  nn.GRU / nn.LSTM         : per time step 3 (GRU) or 4 (LSTM) gates x (input + hidden) x hidden.
  window      = one full forward pass over the 100-row window (what PyTorch runs; DeepLOB/MLP need this per
                new prediction).
  streaming   = per new stored row when a recurrent model is stepped incrementally (per-row layers once +
                head once). For MLP and DeepLOB, streaming = window (no recurrent state to reuse).
Software latency: batch 1, CPU, 1 thread, eval mode, parallel scan, median of 200 timed calls after 30 warm-up
calls. It is a software reference only, not an FPGA latency.

    .venv/bin/python scripts/features/model_costs.py --run-dir results/features_neural_k10_s0
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from minrnn.models import build_model, set_inference_mode  # noqa: E402

T = 100
RECURRENT = ("mingru", "minlstm", "gru", "lstm")


def macs(model, n_feat):
    tot = {"linear_conv": 0, "rnn": 0, "head": 0}

    def lin(name):
        def f(mod, inp, out):
            x = inp[0]
            if isinstance(mod, nn.Linear):
                m = (x.numel() // mod.in_features) * mod.in_features * mod.out_features
            elif isinstance(mod, nn.Conv1d):
                m = out.shape[0] * mod.out_channels * (mod.in_channels // mod.groups) * mod.kernel_size[0] * out.shape[-1]
            else:  # Conv2d
                m = (out.shape[0] * mod.out_channels * (mod.in_channels // mod.groups)
                     * mod.kernel_size[0] * mod.kernel_size[1] * out.shape[-2] * out.shape[-1])
            tot["head" if name.endswith("head") or name.endswith("fc") else "linear_conv"] += m
        return f

    def rnn(mod, inp, out):
        x = inp[0]
        steps = x.shape[1] if mod.batch_first else x.shape[0]
        g = 3 if isinstance(mod, nn.GRU) else 4
        tot["rnn"] += steps * g * (mod.input_size + mod.hidden_size) * mod.hidden_size
    hs = []
    for n, m in model.named_modules():
        if isinstance(m, (nn.Linear, nn.Conv1d, nn.Conv2d)):
            hs.append(m.register_forward_hook(lin(n)))
        elif isinstance(m, (nn.GRU, nn.LSTM)):
            hs.append(m.register_forward_hook(rnn))
    with torch.no_grad():
        model(torch.zeros(1, T, n_feat))
    for h in hs:
        h.remove()
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    out = {}
    for pt in sorted(glob.glob(os.path.join(a.run_dir, "*.pt"))):
        ck = torch.load(pt, map_location="cpu", weights_only=False)
        c = ck["config"]
        m = build_model(c["model"], n_features=c["n_features"], d_model=c["d_model"], n_layers=c["n_layers"],
                        expansion=c["expansion"], dropout=c["dropout"], use_conv=c["use_conv"], use_mlp=c["use_mlp"],
                        use_last_rows=c.get("use_last_rows"), mlp_rows=c.get("mlp_rows", 1),
                        mlp_hidden=c.get("mlp_hidden", 128))
        m.load_state_dict(ck["model_state"])
        m.eval()
        set_inference_mode(m, "parallel")
        mc = macs(m, c["n_features"])
        window = sum(mc.values())
        rows = c.get("use_last_rows") or T
        if c["model"] in RECURRENT:
            streaming = (mc["linear_conv"] + mc["rnn"]) // rows + mc["head"]
        else:
            streaming = window
        x = torch.randn(1, T, c["n_features"])
        with torch.no_grad():
            for _ in range(30):
                m(x)
            ts = []
            for _ in range(200):
                t0 = time.perf_counter()
                m(x)
                ts.append(time.perf_counter() - t0)
        name = os.path.basename(pt)[:-3]
        out[name] = {"model": c["model"], "features": c["feature_set"], "rows_seen": rows if c["model"] != "mlp" else c.get("mlp_rows", 1),
                     "params": int(sum(p.numel() for p in m.parameters())), "window_macs": int(window),
                     "streaming_macs_per_row": int(streaming), "mac_breakdown": mc,
                     "cpu1_latency_ms_median": float(np.median(ts) * 1e3), "cpu1_latency_ms_p90": float(np.quantile(ts, 0.9) * 1e3)}
        print(name, out[name]["params"], out[name]["window_macs"], out[name]["streaming_macs_per_row"],
              f"{out[name]['cpu1_latency_ms_median']:.2f} ms", flush=True)
    with open(os.path.join(a.run_dir, "model_costs.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
