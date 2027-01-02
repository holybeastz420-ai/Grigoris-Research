"""Small contract checks. No optimization and no selection on generated results."""

import numpy as np
import torch
from torch.nn import functional as F

from pilot import build, net
from source import condition, create, dataset, verify_sdpa
from trajectory import Exact


def check_author():
    x, label = dataset()
    mask = x[:, 0] > 0
    u = mask.float().sum(1) @ torch.arange(64).float() / 21
    v = mask.float().sum(2) @ torch.arange(64).float() / 21
    assert sorted(zip(u.tolist(), v.tolist())) == [
        (cx, cy) for cx in [*range(2, 12), *range(52, 62)] for cy in range(2, 62)]
    assert (label.long() == (u > 31).long()).all()
    verify_sdpa()
    torch.manual_seed(123)
    den, dif, cfg = create("ddpm", 16, 1, True)
    clf, train, _ = create("clf", 16, 2)
    assert len(dif.timestep_map) == 64 and train.num_timesteps == 4000
    np.testing.assert_allclose(dif.alphas_cumprod, train.alphas_cumprod[dif.timestep_map])
    # The implementation must weight each log probability by 30, not their average.
    im = x[:2].requires_grad_()
    t = torch.tensor([123, 678])
    grad = condition(clf)(im, t)
    logits = clf(im, t)
    assert logits.shape == (2, 1000)
    margin = logits[:, 0] - logits[:, 1]
    manual = torch.autograd.grad((30*(F.logsigmoid(margin)+F.logsigmoid(-margin))).sum(), im)[0]
    assert manual.abs().max() > 0
    torch.testing.assert_close(grad, manual, rtol=2.e-4, atol=2.e-6)
    with torch.no_grad():
        # Verify the code path through both respaced wrappers passes original time.
        y = []
        hook = clf.register_forward_pre_hook(lambda mod, a: y.append(a[1].tolist()))
        out = dif.p_sample(den, im, torch.tensor([1, 60]), cond_fn=condition(clf), model_kwargs={})
        hook.remove()
    assert y == [[dif.timestep_map[1], dif.timestep_map[60]]]
    assert out["sample"].shape == im.shape
    print("source geometry, weights, time map and variance sampler OK")


def check_pilot():
    torch.manual_seed(56)
    x = torch.randn(3, 1, 16, 16)
    c = torch.arange(3)
    s = torch.ones(3)
    # Ensure the equivariance check isn't trivially passed by a zero last layer.
    torus, coord = [], []
    for arch, values in [("torus", torus), ("coord", coord)]:
        torch.manual_seed(8721)
        den = build(arch)
        with torch.no_grad():
            den.absolute.fill_(.3)
            den.o[-1].weight.normal_(0., .1)
            out = net.den(den, x, s, c)
            for k in [1, 4, 6]:
                roll = net.den(den, x.roll(k, 3), s, c).roll(-k, 3)
                values.append((roll-out).abs().max().item())
    assert max(torus) < 2.e-5 and min(coord) > .01, (torus, coord)
    exact = Exact("position", 0)
    assert all((p.view(-1, 16, 16)[:, :, 7:9] == 0).all() for p in exact.cloud)
    for sigma in (.02, 1., 12.):
        a, b, u, g = exact.means(x, sigma)
        assert (g[:, :, :, 7:9] == -1).all()
    print("cyclic x vs coordinate positive control", torus, coord)
    print("posterior identity and training mass", exact.mass)


if __name__ == "__main__":
    check_author()
    check_pilot()
