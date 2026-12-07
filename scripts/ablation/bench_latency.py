"""
Batch-size-1 software inference latency for the four ablation variants (trained checkpoints).
Software (PyTorch) latency only; it is NOT an FPGA latency.

  .venv/bin/python scripts/ablation/bench_latency.py  -> results/_archive_historical/ablation_k10_s0/latency.json

For each variant and device (mps, cpu):
  parallel   : one (1, 100, 40) window, minLSTM in log-space parallel-scan mode
  sequential : the same window, minLSTM stepped event by event (100 recurrent steps per block)
Protocol: model.eval(), torch.no_grad(), fixed input, 50 warm-up calls, N timed calls, each call
followed by an explicit device synchronisation (torch.mps.synchronize()) before the timer stops.
"""
import os
import sys

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import json
import time

import numpy as np
import torch

from minrnn.models import build_model, set_inference_mode

OUT = "results/_archive_historical/ablation_k10_s0"
CKPTS = {"A0_baseline": "results/_archive_historical/main/minlstm_k10_s0.pt",
         "A1_no_mlp": f"{OUT}/A1_no_mlp.pt",
         "A2_no_conv": f"{OUT}/A2_no_conv.pt",
         "A3_no_mlp_no_conv": f"{OUT}/A3_no_mlp_no_conv.pt"}


def sync(dev):
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def bench(fn, dev, warm, runs):
    for _ in range(warm):
        fn()
    sync(dev)
    ts = []
    for _ in range(runs):
        t = time.perf_counter()
        fn()
        sync(dev)
        ts.append((time.perf_counter() - t) * 1e3)
    ts = np.array(ts)
    return {"median_ms": float(np.median(ts)), "p95_ms": float(np.percentile(ts, 95)),
            "mean_ms": float(ts.mean()), "min_ms": float(ts.min()), "runs": runs, "warmup": warm}


def main():
    torch.manual_seed(0)
    x_cpu = torch.randn(1, 100, 40)
    devs = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    res = {"torch": torch.__version__, "threads_cpu": torch.get_num_threads(), "results": {}}
    for vid, path in CKPTS.items():
        ck = torch.load(path, map_location="cpu", weights_only=False)
        c = ck["config"]
        for d in devs:
            dev = torch.device(d)
            m = build_model("minlstm", n_features=40, d_model=c["d_model"], n_layers=c["n_layers"],
                            expansion=c["expansion"], dropout=c["dropout"], use_conv=c["use_conv"],
                            use_mlp=c["use_mlp"])
            m.load_state_dict(ck["model_state"])
            m = m.to(dev).eval()
            x = x_cpu.to(dev)
            for mode, runs in (("parallel", 500), ("sequential", 100)):
                set_inference_mode(m, mode)
                r = bench(lambda: m(x), dev, 50, runs)
                res["results"].setdefault(vid, {}).setdefault(d, {})[mode] = r
                print(f"{vid:18s} {d:4s} {mode:10s} median {r['median_ms']:8.3f} ms  p95 {r['p95_ms']:8.3f} ms",
                      flush=True)
    json.dump(res, open(f"{OUT}/latency.json", "w"), indent=1)


if __name__ == "__main__":
    main()
