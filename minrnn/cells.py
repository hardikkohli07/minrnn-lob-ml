"""
minGRU / minLSTM, ported from "Were RNNs All We Needed?" (Feng et al.), Appendix B
(log-space version), with three small fixes to the published listings:

  1. Listing 2 refers to `tilde_h` but defines `h_tilde` (NameError) - irrelevant here since
     we only use the log-space path, but noted for completeness.
  2. Listing 8 computes log(h_0) with log_g(h_0) while Listing 10 uses torch.log(h_0).
     These are not the same convention. Here h_0 is always given in *hidden-state space*
     (must be > 0) and we take torch.log(h_0) in both cells, so parallel and sequential
     modes agree exactly (verified in tests/test_equivalence.py).
  3. With h_0 = None we use a zero initial state by simply omitting the h_0 term from the
     scan (log(0) = -inf would otherwise appear in the graph).

Training uses the parallel (log-space) mode; streaming inference uses `step()`.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def g(x):
    return torch.where(x >= 0, x + 0.5, torch.sigmoid(x))


def log_g(x):
    return torch.where(x >= 0, (F.relu(x) + 0.5).log(), -F.softplus(-x))


def parallel_scan_log(log_coeffs, log_values, log_h0=None):
    """Computes h_t = a_t * h_{t-1} + b_t for all t in parallel (Heinsen, 2023).

    log_coeffs: (B, T, D) = log a_{1:T}
    log_values: (B, T, D) = log b_{1:T}
    log_h0:     (B, 1, D) or None (zero initial state)
    returns h_{1:T}: (B, T, D)
    """
    a_star = torch.cumsum(log_coeffs, dim=1)                      # log prod_{r<=t} a_r
    if log_h0 is not None:
        a_star = F.pad(a_star, (0, 0, 1, 0))                      # a*_0 = 0
        log_values = torch.cat([log_h0, log_values], dim=1)
        log_h = a_star + torch.logcumsumexp(log_values - a_star, dim=1)
        return torch.exp(log_h)[:, 1:]
    log_h = a_star + torch.logcumsumexp(log_values - a_star, dim=1)
    return torch.exp(log_h)


def _sequential(cell, x, h_0):
    """Run the recurrence step by step (paper: 'At inference time, the sequential modes are used')."""
    h = h_0 if h_0 is not None else x.new_zeros(x.shape[0], 1, cell.d_hidden)
    out = []
    for t in range(x.shape[1]):
        h = cell.step(x[:, t:t + 1], h)
        out.append(h)
    return torch.cat(out, 1)


class MinGRU(nn.Module):
    """h_t = (1 - z_t) * h_{t-1} + z_t * g(Linear(x_t)),   z_t = sigmoid(Linear(x_t))"""

    def __init__(self, d_in, d_hidden, bias=True):
        super().__init__()
        self.d_hidden = d_hidden
        self.linear = nn.Linear(d_in, 2 * d_hidden, bias=bias)  # [z | h~] fused
        self.inference_mode = "parallel"   # or "sequential" (used only when not training)

    def forward(self, x, h_0=None):                    # parallel / training mode
        if not self.training and self.inference_mode == "sequential":
            return _sequential(self, x, h_0)
        k, h_lin = self.linear(x).chunk(2, dim=-1)
        log_z = -F.softplus(-k)
        log_coeffs = -F.softplus(k)                     # log(1 - z)
        log_tilde_h = log_g(h_lin)
        log_h0 = None if h_0 is None else torch.log(h_0)
        return parallel_scan_log(log_coeffs, log_z + log_tilde_h, log_h0)

    def step(self, x_t, h_prev):                        # sequential / inference mode
        k, h_lin = self.linear(x_t).chunk(2, dim=-1)
        z = torch.sigmoid(k)
        return (1 - z) * h_prev + z * g(h_lin)


class MinLSTM(nn.Module):
    """minLSTM with length-independence scaling:
       f' = f/(f+i), i' = i/(f+i),  h_t = f' * h_{t-1} + i' * g(Linear(x_t))"""

    def __init__(self, d_in, d_hidden, bias=True, forget_bias=0.0):
        super().__init__()
        self.d_hidden = d_hidden
        self.linear = nn.Linear(d_in, 3 * d_hidden, bias=bias)  # [f | i | h~] fused
        self.inference_mode = "parallel"   # or "sequential" (used only when not training)
        if bias and forget_bias != 0.0:
            with torch.no_grad():
                self.linear.bias[:d_hidden] += forget_bias       # Appendix D.4 init trick

    def forward(self, x, h_0=None):
        if not self.training and self.inference_mode == "sequential":
            return _sequential(self, x, h_0)
        f_lin, i_lin, h_lin = self.linear(x).chunk(3, dim=-1)
        diff = F.softplus(-f_lin) - F.softplus(-i_lin)
        log_f = -F.softplus(diff)
        log_i = -F.softplus(-diff)
        log_tilde_h = log_g(h_lin)
        log_h0 = None if h_0 is None else torch.log(h_0)
        return parallel_scan_log(log_f, log_i + log_tilde_h, log_h0)

    def step(self, x_t, h_prev):
        f_lin, i_lin, h_lin = self.linear(x_t).chunk(3, dim=-1)
        f, i = torch.sigmoid(f_lin), torch.sigmoid(i_lin)
        s = f + i
        return (f / s) * h_prev + (i / s) * g(h_lin)
