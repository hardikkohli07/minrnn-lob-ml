"""Time one training step per model on CPU and MPS so you can pick --device and estimate sweep time."""
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
import torch.nn.functional as F
from minrnn.models import build_model

devs = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []) + \
       (["cuda"] if torch.cuda.is_available() else [])
steps_per_epoch = 204_000 // 256
for dev in devs:
    print(f"== {dev}")
    for m in ["minlstm", "mingru", "lstm", "gru", "transformer", "deeplob"]:
        torch.manual_seed(0)
        net = build_model(m).to(dev)
        opt = torch.optim.AdamW(net.parameters())
        x, y = torch.randn(256, 100, 40, device=dev), torch.randint(0, 3, (256,), device=dev)
        try:
            for i in range(8):
                if i == 3:
                    if dev == "mps": torch.mps.synchronize()
                    t = time.perf_counter()
                loss = F.cross_entropy(net(x), y)
                opt.zero_grad(); loss.backward(); opt.step()
            if dev == "mps": torch.mps.synchronize()
            dt = (time.perf_counter() - t) / 5
            print(f"  {m:12s} {dt*1e3:7.1f} ms/step  ~{dt*steps_per_epoch/60:5.1f} min/epoch")
        except Exception as e:
            print(f"  {m:12s} FAILED: {type(e).__name__}: {e}")
