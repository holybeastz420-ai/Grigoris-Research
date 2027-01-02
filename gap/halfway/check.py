"""Algebra, geometry and input checks without fitting models or sampling."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from halfway.measure import count, mixed, stamp_info, translated
from halfway.protocol import data, LAM, broken
from halfway.sample import FirstTwo, source_condition
from halfway.probe import diagnostics


class Three(nn.Module):
    def forward(self, x, t):
        s = x.square().mean((2, 3))
        return torch.cat([s[:, :1], x[:, 1:2, 0, 0], x[:, 2:3, -1, 0], s], 1)


def gradients():
    torch.manual_seed(20270102)
    x = torch.randn(5, 3, 16, 16, requires_grad=True)
    t = torch.arange(5)
    m = Three()
    logits = m(x, t)[:, :3]
    lp = F.log_softmax(logits, 1)
    norm = F.log_softmax(logits[:, :2], 1).sum(1)
    accept = 2*torch.logsumexp(lp[:, :2], 1)
    torch.testing.assert_close(lp[:, :2].sum(1), norm+accept)
    reject_grad = source_condition(m, "reject")(x, t)
    control_grad = source_condition(FirstTwo(m), "renorm")(x, t)
    separate = torch.autograd.grad(accept.sum()*LAM["source"], x)[0]
    torch.testing.assert_close(reject_grad-control_grad, separate, rtol=5e-5, atol=1.e-5)
    assert separate.abs().max() > 0
    print("Source gradient difference matches 2 log acceptance, max absolute error",
          (reject_grad-control_grad-separate).abs().max().item())
    p = broken.Clf3(3).eval()
    u = torch.randn(30, 1, 16, 16)
    s = torch.zeros(len(u))
    torch.testing.assert_close(FirstTwo(p)(u, s), p(u, s)[:, :2])
    diagnostics(p(u, s))


def geometry():
    raw = np.full((16, 16), -1, dtype="f4")
    raw[2:4, 7:12] = 1.
    tpl = raw.reshape(1, 256), np.array([.5])
    for task, n in [("position", 15), ("length", 180)]:
        lib, _ = translated(task, tpl)
        assert len(lib) == n
        for frame in lib.reshape(-1, 16, 16):
            x, y, stamp = stamp_info(frame)
            if task == "position":
                assert x == 7
            assert stamp.shape == (2, 5) and np.all(stamp == 1.)
    assert count(raw > 0) == 1 and not mixed(raw > 0)
    raw[3:10, 7:9] = 1
    assert count(raw > 0) == 1 and mixed(raw > 0)
    raw[11:13, 12:14] = 1
    assert count(raw > 0) == 2
    # A 180° transform preserves the angle, reflecting both center offsets.
    for z in [.1, .9]:
        a = data.render("orientation", z, .35, .15)
        b = data.render("orientation", z, .65, .85)
        np.testing.assert_array_equal(a[::-1, ::-1], b)
    print("Translation, connected components, mixed-direction and slope checks passed")


if __name__ == "__main__":
    gradients()
    geometry()
