"""
MAC counting for LOBModel variants (added for the Conv4/MLP ablation; does not modify the model code).

Convention
----------
* Only multiply-accumulates of nn.Linear and nn.Conv1d layers are counted (weights x activations).
  LayerNorm, GELU, the minLSTM gate/scan element-wise arithmetic, residual adds and biases are NOT
  counted (they are listed separately as element-wise op counts would be implementation specific).
* "window" MACs = one forward pass of a single (1, 100, 40) window exactly as PyTorch executes it:
  every per-token layer runs on all 100 events, the classification head runs once (on x[:, -1]).
* "streaming" MACs = cost of one new event when the model is run recurrently (sequential mode):
  every per-token layer runs on one event and the head runs once. The causal Conv4 is a 4-tap FIR,
  so per event it costs d*4 MACs (plus a 3-deep shift register of d values per block).
* "last-step-pruned window" = window MACs if the final block's down-projection and MLP are only
  evaluated at the last event (the head only reads x[:, -1]); the final block's minLSTM still has to
  run over all 100 events. Reported because an FPGA implementation would exploit this.
"""
import torch
import torch.nn as nn


def count_macs(model, T=100, n_features=40):
    macs, order = {}, []

    def hook(name):
        def f(mod, inp, out):
            x = inp[0]
            if isinstance(mod, nn.Linear):
                tokens = x.numel() // mod.in_features
                m = tokens * mod.in_features * mod.out_features
            else:  # Conv1d
                L_out = out.shape[-1]
                m = out.shape[0] * mod.out_channels * (mod.in_channels // mod.groups) * mod.kernel_size[0] * L_out
            macs[name] = macs.get(name, 0) + m
            order.append(name)
        return f

    hs = [mod.register_forward_hook(hook(n)) for n, mod in model.named_modules()
          if isinstance(mod, (nn.Linear, nn.Conv1d))]
    was = model.training
    model.eval()
    p = next(model.parameters())
    with torch.no_grad():
        model(torch.zeros(1, T, n_features, device=p.device, dtype=p.dtype))
    model.train(was)
    for h in hs:
        h.remove()

    total = sum(macs.values())
    head = sum(v for k, v in macs.items() if k.startswith("head"))
    per_token = total - head
    streaming = per_token // T + head
    # last-step pruning: last block's down + mlp only on one token
    last = f"blocks.{len(model.blocks) - 1}."
    prunable = sum(v for k, v in macs.items() if k.startswith(last) and (".down" in k or ".mlp" in k))
    pruned = total - prunable + prunable // T

    def group(k):
        if k.startswith("embed"):
            return "embed"
        if k.startswith("head"):
            return "head"
        for part in ("conv", "mixer", "down", "mlp"):
            if f".{part}" in k:
                return part
        return k
    by_group = {}
    for k, v in macs.items():
        by_group[group(k)] = by_group.get(group(k), 0) + v
    return {"total": total, "streaming_per_event": streaming, "last_step_pruned": pruned,
            "by_module": macs, "by_group": by_group}
