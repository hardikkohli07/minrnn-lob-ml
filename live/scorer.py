"""
LiveScorer: rolling-window inference identical to training.

For each symbol we keep the last T raw events; features are recomputed on the buffer with the SAME
`featurize` used in training and the training normalisation (mu/sd) stored in the checkpoint, so
there is no train/serve skew. Parallel mode is used (identical outputs to the sequential recurrence,
~1e-6 logit difference, verified in tests/test_equivalence.py) and is fast enough on a laptop CPU.
"""
from collections import defaultdict, deque

import numpy as np
import torch

from minrnn.features import apply_norm, featurize, mid_price, valid_rows
from minrnn.models import build_model, set_inference_mode


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    c = ck["config"]
    if c["model"] == "deeplob":
        raise ValueError("live scoring supports the minRNN / LSTM / GRU / Transformer models")
    model = build_model(c["model"], n_features=c["n_features"], d_model=c["d_model"],
                        n_layers=c["n_layers"], expansion=c["expansion"], dropout=0.0,
                        use_conv=c["use_conv"], use_mlp=c["use_mlp"])
    model.load_state_dict(ck["model_state"])
    model.to(device).eval()
    set_inference_mode(model, "parallel")
    return model, ck


class LiveScorer:
    def __init__(self, ckpt_path, device="cpu"):
        self.model, self.ck = load_checkpoint(ckpt_path, device)
        c = self.ck["config"]
        self.T, self.levels, self.fset = c["window"], c["levels"], c["feature_set"]
        self.mu, self.sd = self.ck["mu"], self.ck["sd"]
        self.device = device
        # T+1 events: the oldest one only supplies the "previous event" for the first window row, so every
        # row's features equal those computed on the full series during training.
        self.buf = defaultdict(lambda: deque(maxlen=self.T + 1))

    def push(self, symbol, ev):
        """ev: (>=levels, 4) raw event. Returns (mid, probs[3] = up/stationary/down) or (mid, None) while
        warming up, or (None, None) if the event is unusable."""
        ev = np.asarray(ev, dtype=np.float64)[: self.levels]
        if not valid_rows(ev[None])[0]:
            return None, None
        buf = self.buf[symbol]
        buf.append(ev)
        mid = float(mid_price(ev[None])[0])
        if len(buf) < self.T:
            return mid, None
        rows = list(buf)
        return mid, self._probs(rows)

    def _probs(self, rows):
        feats = featurize(np.stack(rows), self.levels, self.fset)[-self.T:]
        x = torch.from_numpy(apply_norm(feats, self.mu, self.sd)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            return torch.softmax(self.model(x), -1)[0].cpu().numpy()
