"""Parallel (log-space, training) mode must equal the sequential (inference) recurrence."""
import torch
from minrnn.cells import MinGRU, MinLSTM


def check(cell_cls, h0_given, **kw):
    torch.manual_seed(0)
    B, T, D, H = 4, 100, 16, 32
    cell = cell_cls(D, H, **kw).double()
    x = torch.randn(B, T, D, dtype=torch.double) * 3
    h0 = torch.rand(B, 1, H, dtype=torch.double) + 0.1 if h0_given else None
    hp = cell(x, h0)
    h = h0 if h0_given else torch.zeros(B, 1, H, dtype=torch.double)
    hs = []
    for t in range(T):
        h = cell.step(x[:, t:t + 1], h)
        hs.append(h)
    err = (hp - torch.cat(hs, 1)).abs().max().item()
    assert err < 1e-9, err
    return err


def test_all():
    for cls in (MinGRU, MinLSTM):
        for h0 in (False, True):
            print(cls.__name__, "h0" if h0 else "zero-h0", "max |parallel - sequential| =",
                  f"{check(cls, h0):.2e}")
    check(MinLSTM, True, forget_bias=3.0)
    # gradients flow and are finite
    cell = MinLSTM(8, 16)
    cell(torch.randn(2, 50, 8)).sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in cell.parameters())
    print("OK")


if __name__ == "__main__":
    test_all()
